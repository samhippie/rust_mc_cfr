//! Kuhn poker (Kuhn 1950), the smallest standard poker benchmark
//!
//! Three cards (J, Q, K), one card each, ante of 1, a single bet of 1.
//! P1 always acts first. The game value for P1 is -1/18 ≈ -0.0556.

use std::fmt::{Display, Formatter};

use crate::game::{Game, Infoset, Player};

#[derive(Debug, Clone, Copy, PartialEq, Hash)]
pub enum Action {
    /// Check, or fold when facing a bet
    Pass,
    /// Bet, or call when facing a bet
    Bet,
}

const CARD_NAMES: [&str; 3] = ["J", "Q", "K"];

#[derive(Clone, Debug)]
pub struct KuhnPoker {
    /// None until the deal (a chance node)
    cards: Option<(u8, u8)>,
    history: Vec<Action>,
}

impl KuhnPoker {
    pub fn new() -> KuhnPoker {
        KuhnPoker { cards: None, history: vec![] }
    }

    pub fn manual_new(cards: (u8, u8)) -> KuhnPoker {
        KuhnPoker { cards: Some(cards), history: vec![] }
    }

    fn current_player(&self) -> Player {
        if self.history.len().is_multiple_of(2) { Player::P1 } else { Player::P2 }
    }
}

impl Default for KuhnPoker {
    fn default() -> Self {
        Self::new()
    }
}

impl Game for KuhnPoker {
    type Action = Action;

    fn get_turn(&self) -> (Player, Vec<Action>) {
        (self.current_player(), vec![Action::Pass, Action::Bet])
    }

    fn take_turn(&mut self, player: Player, action: &Action) {
        assert!(self.cards.is_some(), "Tried to move before the deal");
        assert_eq!(player, self.current_player(), "Tried to take turn with wrong player");
        assert!(self.get_reward().is_none(), "Tried to move in a finished game");
        self.history.push(*action);
    }

    fn get_reward(&self) -> Option<f32> {
        use Action::*;
        let (c1, c2) = self.cards?;
        let showdown = if c1 > c2 { 1.0 } else { -1.0 };
        match self.history[..] {
            [Pass, Pass] => Some(showdown),
            [Pass, Bet, Pass] => Some(-1.0),
            [Pass, Bet, Bet] => Some(2.0 * showdown),
            [Bet, Pass] => Some(1.0),
            [Bet, Bet] => Some(2.0 * showdown),
            _ => None,
        }
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let cards = self.cards.expect("No infoset before the deal");
        Infoset::new((*player.lens(&cards), &self.history))
    }

    fn get_summary_string(&self, player: Player) -> String {
        let card = self.cards.map(|c| CARD_NAMES[*player.lens(&c) as usize]).unwrap_or("?");
        format!("{} holds {} | {}", player, card, history_string(&self.history))
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        if self.cards.is_some() {
            return None;
        }
        let mut outcomes = vec![];
        for c1 in 0..3 {
            for c2 in 0..3 {
                if c1 != c2 {
                    outcomes.push((KuhnPoker::manual_new((c1, c2)), 1.0 / 6.0));
                }
            }
        }
        Some(outcomes)
    }
}

fn history_string(history: &[Action]) -> String {
    if history.is_empty() {
        return String::from("-");
    }
    history.iter().map(|a| format!("{}", a)).collect::<Vec<_>>().join(" ")
}

impl Display for KuhnPoker {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.cards {
            Some((c1, c2)) => write!(f, "P1: {}, P2: {}", CARD_NAMES[c1 as usize], CARD_NAMES[c2 as usize])?,
            None => write!(f, "(not dealt)")?,
        }
        write!(f, " | {}", history_string(&self.history))
    }
}

impl Display for Action {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Action::Pass => "pass",
            Action::Bet => "bet",
        };
        write!(f, "{}", s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Action::*;

    fn play(cards: (u8, u8), actions: &[Action]) -> Option<f32> {
        let mut game = KuhnPoker::manual_new(cards);
        for a in actions {
            let (p, _) = game.get_turn();
            game.take_turn(p, a);
        }
        game.get_reward()
    }

    #[test]
    fn payoffs() {
        assert_eq!(play((2, 0), &[Pass, Pass]), Some(1.0));
        assert_eq!(play((0, 2), &[Pass, Pass]), Some(-1.0));
        assert_eq!(play((2, 0), &[Pass, Bet, Pass]), Some(-1.0));
        assert_eq!(play((2, 0), &[Pass, Bet, Bet]), Some(2.0));
        assert_eq!(play((0, 1), &[Bet, Pass]), Some(1.0));
        assert_eq!(play((0, 1), &[Bet, Bet]), Some(-2.0));
        assert_eq!(play((0, 1), &[Bet]), None);
    }

    #[test]
    fn deal_is_a_chance_node() {
        let outcomes = KuhnPoker::new().chance_outcomes().unwrap();
        assert_eq!(outcomes.len(), 6);
        let total: f64 = outcomes.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-9);
        assert!(outcomes[0].0.chance_outcomes().is_none());
    }
}
