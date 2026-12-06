//! Leduc hold'em (Southey et al. 2005), the standard "next step up" from Kuhn poker
//!
//! Six cards (two each of J, Q, K). Each player antes 1 and gets one private card.
//! There are two betting rounds, with a public card revealed between them.
//! Raises are 2 in the first round and 4 in the second, with at most two raises a round.
//! A private card that pairs the public card wins, otherwise the higher private card wins.
//! P1 acts first in both rounds. Rules match OpenSpiel's `leduc_poker`.
//! The game value for P1 is about -0.0856.
//!
//! Infosets use card ranks only (suit isomorphism), so there are 288 of them.

use std::fmt::{Display, Formatter};

use crate::game::{Game, Infoset, Player};

#[derive(Debug, Clone, Copy, PartialEq, Hash)]
pub enum Action {
    Fold,
    /// Check, or call a raise
    Call,
    /// Bet, or raise a bet
    Raise,
}

const RANK_NAMES: [&str; 3] = ["J", "Q", "K"];
const RAISE_AMOUNTS: [u32; 2] = [2, 4];
const MAX_RAISES: u8 = 2;

/// Cards are 0..6; rank is card / 2
fn rank(card: u8) -> u8 {
    card / 2
}

#[derive(Clone, Debug)]
pub struct Leduc {
    /// None until the deal
    cards: Option<(u8, u8)>,
    public: Option<u8>,
    round: usize,
    histories: [Vec<Action>; 2],
    /// Chips each player has put in the pot
    contributions: (u32, u32),
    num_raises: u8,
    num_calls: u8,
    current: Player,
    folded: Option<Player>,
}

impl Leduc {
    pub fn new() -> Leduc {
        Leduc {
            cards: None,
            public: None,
            round: 0,
            histories: [vec![], vec![]],
            contributions: (1, 1),
            num_raises: 0,
            num_calls: 0,
            current: Player::P1,
            folded: None,
        }
    }

    pub fn manual_new(cards: (u8, u8)) -> Leduc {
        let mut game = Leduc::new();
        game.cards = Some(cards);
        game
    }

    fn stakes(&self) -> u32 {
        self.contributions.0.max(self.contributions.1)
    }

    fn round_over(&self) -> bool {
        (self.num_raises == 0 && self.num_calls == 2) || (self.num_raises > 0 && self.num_calls == 1)
    }

    /// Waiting for the public card
    fn needs_public_card(&self) -> bool {
        self.round == 1 && self.public.is_none() && self.folded.is_none()
    }

    fn is_over(&self) -> bool {
        self.folded.is_some() || (self.round == 1 && self.round_over())
    }

    fn hand_strength(&self, player: Player) -> u8 {
        let private = rank(*player.lens(&self.cards.unwrap()));
        let public = rank(self.public.unwrap());
        if private == public { 10 + private } else { private }
    }
}

impl Default for Leduc {
    fn default() -> Self {
        Self::new()
    }
}

impl Game for Leduc {
    type Action = Action;

    fn get_turn(&self) -> (Player, Vec<Action>) {
        let mut actions = vec![];
        if self.stakes() > *self.current.lens(&self.contributions) {
            actions.push(Action::Fold);
        }
        actions.push(Action::Call);
        if self.num_raises < MAX_RAISES {
            actions.push(Action::Raise);
        }
        (self.current, actions)
    }

    fn take_turn(&mut self, player: Player, action: &Action) {
        assert!(self.cards.is_some() && !self.needs_public_card(), "Tried to move at a chance node");
        assert_eq!(player, self.current, "Tried to take turn with wrong player");
        assert!(!self.is_over(), "Tried to move in a finished game");

        self.histories[self.round].push(*action);
        let stakes = self.stakes();
        match action {
            Action::Fold => {
                self.folded = Some(player);
                return;
            }
            Action::Call => {
                *player.lens_mut(&mut self.contributions) = stakes;
                self.num_calls += 1;
            }
            Action::Raise => {
                assert!(self.num_raises < MAX_RAISES, "Too many raises");
                *player.lens_mut(&mut self.contributions) = stakes + RAISE_AMOUNTS[self.round];
                self.num_raises += 1;
                self.num_calls = 0;
            }
        }

        if self.round_over() && self.round == 0 {
            self.round = 1;
            self.num_raises = 0;
            self.num_calls = 0;
            self.current = Player::P1;
        } else {
            self.current = player.other();
        }
    }

    fn get_reward(&self) -> Option<f32> {
        if let Some(folder) = self.folded {
            return Some(match folder {
                Player::P1 => -(self.contributions.0 as f32),
                Player::P2 => self.contributions.1 as f32,
            });
        }
        if !self.is_over() {
            return None;
        }
        let (s1, s2) = (self.hand_strength(Player::P1), self.hand_strength(Player::P2));
        let pot = self.contributions.0 as f32;
        Some(if s1 > s2 { pot } else if s1 < s2 { -pot } else { 0.0 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let cards = self.cards.expect("No infoset before the deal");
        Infoset::new((rank(*player.lens(&cards)), self.public.map(rank), &self.histories))
    }

    fn get_summary_string(&self, player: Player) -> String {
        let card = self.cards.map(|c| RANK_NAMES[rank(*player.lens(&c)) as usize]).unwrap_or("?");
        let public = self.public.map(|c| RANK_NAMES[rank(c) as usize]).unwrap_or("-");
        format!("{} holds {}, public {} | {} / {}",
            player, card, public, history_string(&self.histories[0]), history_string(&self.histories[1]))
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        if self.cards.is_none() {
            let mut outcomes = vec![];
            for c1 in 0..6 {
                for c2 in 0..6 {
                    if c1 != c2 {
                        let mut game = self.clone();
                        game.cards = Some((c1, c2));
                        outcomes.push((game, 1.0 / 30.0));
                    }
                }
            }
            Some(outcomes)
        } else if let Some((c1, c2)) = self.cards.filter(|_| self.needs_public_card()) {
            Some((0..6).filter(|&c| c != c1 && c != c2).map(|c| {
                let mut game = self.clone();
                game.public = Some(c);
                (game, 1.0 / 4.0)
            }).collect())
        } else {
            None
        }
    }
}

fn history_string(history: &[Action]) -> String {
    if history.is_empty() {
        return String::from("-");
    }
    history.iter().map(|a| format!("{}", a)).collect::<Vec<_>>().join(" ")
}

impl Display for Leduc {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.cards {
            Some((c1, c2)) => write!(f, "P1: {}, P2: {}", RANK_NAMES[rank(c1) as usize], RANK_NAMES[rank(c2) as usize])?,
            None => write!(f, "(not dealt)")?,
        }
        let public = self.public.map(|c| RANK_NAMES[rank(c) as usize]).unwrap_or("-");
        write!(f, ", public: {}, pot: {:?} | {} / {}", public, self.contributions,
            history_string(&self.histories[0]), history_string(&self.histories[1]))
    }
}

impl Display for Action {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Action::Fold => "fold",
            Action::Call => "call",
            Action::Raise => "raise",
        };
        write!(f, "{}", s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Action::*;

    /// Plays the actions, dealing `public` when the public card is due
    fn play(cards: (u8, u8), public: u8, actions: &[Action]) -> Leduc {
        let mut game = Leduc::manual_new(cards);
        for a in actions {
            if game.needs_public_card() {
                game.public = Some(public);
            }
            let (p, _) = game.get_turn();
            game.take_turn(p, a);
        }
        game
    }

    #[test]
    fn check_check_goes_to_chance() {
        let game = play((0, 2), 4, &[Call, Call]);
        assert!(game.chance_outcomes().map(|o| o.len()) == Some(4));
        assert_eq!(game.get_reward(), None);
    }

    #[test]
    fn showdown_after_raises() {
        // J vs Q, public J: P1 pairs. Round 1: raise, call (3 each). Round 2: raise, re-raise, call (11 each).
        let game = play((0, 2), 1, &[Raise, Call, Raise, Raise, Call]);
        assert_eq!(game.get_reward(), Some(11.0));
    }

    #[test]
    fn fold_payoff() {
        // P1 bets, P2 raises, P1 folds: P1 loses 1 + 2
        let game = play((0, 2), 4, &[Raise, Raise, Fold]);
        assert_eq!(game.get_reward(), Some(-3.0));
    }

    #[test]
    fn tie_splits() {
        let game = play((0, 1), 4, &[Call, Call, Call, Call]);
        assert_eq!(game.get_reward(), Some(0.0));
    }

    #[test]
    fn legal_actions() {
        let game = Leduc::manual_new((0, 2));
        assert_eq!(game.get_turn().1, vec![Call, Raise]);
        let game = play((0, 2), 4, &[Raise, Raise]);
        assert_eq!(game.get_turn().1, vec![Fold, Call]);
    }
}
