//! A family of small poker games with their rules as parameters: Kuhn and Leduc are
//! members (One Card Poker is 13-card Kuhn with a random seat), and the
//! signal-and-betting generator draws its games from it
//!
//! Each player antes and gets one private card from a deck of `ranks` x `suits` cards.
//! Betting rounds follow (check or bet, then fold, call or raise, up to `cap` raises a
//! round, raises of `bets[round]`), with a public card dealt before each round after the
//! first. At a showdown the stronger hand wins the pot: with the standard rule a private
//! card matching more public cards is stronger, then a higher rank; with a seeded table
//! every (private rank, public ranks) gets a random strength. P1 acts first every round.
//! Infosets see ranks only, so suits only change the deal's odds.

use std::fmt::{Display, Formatter};
use std::sync::Arc;

use super::Params;
use crate::game::{Game, Infoset, Player};
use crate::lab::tree::mix;

#[derive(Debug, Clone, Copy, PartialEq, Hash)]
pub enum Action {
    Fold,
    /// Check, or call a raise
    Call,
    /// Bet, or raise a bet
    Raise,
}

impl Display for Action {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", match self { Action::Fold => "f", Action::Call => "c", Action::Raise => "r" })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rules {
    pub ranks: u8,
    pub suits: u8,
    /// Betting rounds, 1 to 3
    pub rounds: u8,
    /// The raise size in each round
    pub bets: Vec<u32>,
    /// Raises allowed per round
    pub cap: u8,
    pub ante: u32,
    /// Draw cards with replacement, so the players' cards are independent
    pub independent: bool,
    /// Showdowns by a seeded random strength table instead of pairs and ranks
    pub table: Option<u64>,
}

impl Rules {
    pub fn kuhn(ranks: u8) -> Rules {
        Rules { ranks, suits: 1, rounds: 1, bets: vec![1], cap: 1, ante: 1, independent: false, table: None }
    }

    pub fn leduc() -> Rules {
        Rules { ranks: 3, suits: 2, rounds: 2, bets: vec![2, 4], cap: 2, ante: 1, independent: false, table: None }
    }

    /// Changes the rules by `key=value` parameters: ranks, suits, rounds, bets (sizes
    /// joined by `-`; the last repeats), cap, ante, independent (0 or 1), table (a seed)
    pub fn with(mut self, params: &Params) -> Result<Rules, String> {
        self.ranks = params.number("ranks", self.ranks)?;
        self.suits = params.number("suits", self.suits)?;
        self.rounds = params.number("rounds", self.rounds)?;
        if let Some(bets) = params.text("bets") {
            self.bets = bets.split('-').map(|b| b.parse().map_err(|_| format!("bets: not a number: {}", b))).collect::<Result<_, _>>()?;
        }
        self.cap = params.number("cap", self.cap)?;
        self.ante = params.number("ante", self.ante)?;
        self.independent = params.number("independent", self.independent as u8)? == 1;
        if params.text("table").is_some() {
            self.table = Some(params.number("table", 0)?);
        }
        self.check()?;
        Ok(self)
    }

    pub fn check(&self) -> Result<(), String> {
        let cards = self.ranks as usize * self.suits as usize;
        if !(1..=3).contains(&self.rounds) || self.ranks < 1 || self.suits < 1 || self.bets.is_empty() || self.cap > 10 {
            return Err(String::from("poker: rounds must be 1 to 3, ranks, suits and bets at least 1, and cap at most 10"));
        }
        if !self.independent && cards < 1 + self.rounds as usize {
            return Err(format!("poker: {} cards can't deal two private and {} public cards", cards, self.rounds - 1));
        }
        Ok(())
    }

    fn bet(&self, round: u8) -> u32 {
        self.bets[(round as usize).min(self.bets.len() - 1)]
    }

    fn cards(&self) -> u8 {
        self.ranks * self.suits
    }

    fn rank(&self, card: u8) -> u8 {
        card / self.suits
    }
}

#[derive(Clone, Debug)]
pub struct Poker {
    rules: Arc<Rules>,
    /// None until the deal
    cards: Option<(u8, u8)>,
    public: Vec<u8>,
    round: u8,
    histories: Vec<Vec<Action>>,
    /// Chips each player has put in the pot
    contributions: (u32, u32),
    raises: u8,
    calls: u8,
    current: Player,
    folded: Option<Player>,
}

impl Poker {
    pub fn new(rules: Rules) -> Poker {
        let ante = rules.ante;
        let rounds = rules.rounds as usize;
        Poker {
            rules: Arc::new(rules),
            cards: None,
            public: vec![],
            round: 0,
            histories: vec![vec![]; rounds],
            contributions: (ante, ante),
            raises: 0,
            calls: 0,
            current: Player::P1,
            folded: None,
        }
    }

    fn stakes(&self) -> u32 {
        self.contributions.0.max(self.contributions.1)
    }

    fn round_over(&self) -> bool {
        (self.raises == 0 && self.calls == 2) || (self.raises > 0 && self.calls == 1)
    }

    fn needs_public_card(&self) -> bool {
        self.cards.is_some() && self.folded.is_none() && self.public.len() < self.round as usize
    }

    fn is_over(&self) -> bool {
        self.folded.is_some() || (self.round == self.rules.rounds - 1 && self.round_over())
    }

    fn strength(&self, player: Player) -> u64 {
        let rules = &self.rules;
        let private = rules.rank(*player.lens(&self.cards.unwrap()));
        let mut public: Vec<u8> = self.public.iter().map(|&c| rules.rank(c)).collect();
        match rules.table {
            Some(seed) => {
                public.sort_unstable();
                let mut words = vec![seed, private as u64];
                words.extend(public.iter().map(|&r| r as u64));
                mix(&words)
            }
            None => {
                let matches = public.iter().filter(|&&r| r == private).count() as u64;
                matches * rules.ranks as u64 + private as u64
            }
        }
    }
}

impl Game for Poker {
    type Action = Action;

    fn get_turn(&self) -> (Player, Vec<Action>) {
        let mut actions = vec![];
        if self.stakes() > *self.current.lens(&self.contributions) {
            actions.push(Action::Fold);
        }
        actions.push(Action::Call);
        if self.raises < self.rules.cap {
            actions.push(Action::Raise);
        }
        (self.current, actions)
    }

    fn take_turn(&mut self, player: Player, action: &Action) {
        assert!(self.cards.is_some() && !self.needs_public_card(), "Tried to move at a chance node");
        assert_eq!(player, self.current, "Tried to take turn with wrong player");
        assert!(!self.is_over(), "Tried to move in a finished game");
        self.histories[self.round as usize].push(*action);
        let stakes = self.stakes();
        match action {
            Action::Fold => {
                self.folded = Some(player);
                return;
            }
            Action::Call => {
                *player.lens_mut(&mut self.contributions) = stakes;
                self.calls += 1;
            }
            Action::Raise => {
                assert!(self.raises < self.rules.cap, "Too many raises");
                *player.lens_mut(&mut self.contributions) = stakes + self.rules.bet(self.round);
                self.raises += 1;
                self.calls = 0;
            }
        }
        if self.round_over() && self.round < self.rules.rounds - 1 {
            self.round += 1;
            self.raises = 0;
            self.calls = 0;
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
        let (s1, s2) = (self.strength(Player::P1), self.strength(Player::P2));
        let pot = self.contributions.0 as f32;
        Some(if s1 > s2 { pot } else if s1 < s2 { -pot } else { 0.0 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let cards = self.cards.expect("No infoset before the deal");
        let public: Vec<u8> = self.public.iter().map(|&c| self.rules.rank(c)).collect();
        Infoset::new((self.rules.rank(*player.lens(&cards)), public, &self.histories))
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        let n = self.rules.cards();
        if self.cards.is_none() {
            let mut outcomes = vec![];
            for c1 in 0..n {
                for c2 in 0..n {
                    if c1 != c2 || self.rules.independent {
                        outcomes.push((Poker { cards: Some((c1, c2)), ..self.clone() }, 0.0));
                    }
                }
            }
            let p = 1.0 / outcomes.len() as f64;
            outcomes.iter_mut().for_each(|o| o.1 = p);
            Some(outcomes)
        } else if let Some((c1, c2)) = self.cards.filter(|_| self.needs_public_card()) {
            let free: Vec<u8> = (0..n).filter(|c| self.rules.independent || (*c != c1 && *c != c2 && !self.public.contains(c))).collect();
            let p = 1.0 / free.len() as f64;
            Some(free.into_iter().map(|c| {
                let mut game = self.clone();
                game.public.push(c);
                (game, p)
            }).collect())
        } else {
            None
        }
    }
}

impl Display for Poker {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "cards {:?}, public {:?}, ", self.cards, self.public)?;
        for round in &self.histories {
            for a in round {
                write!(f, "{}", a)?;
            }
            write!(f, "/")?;
        }
        Ok(())
    }
}

/// The signal-and-betting generator: rules drawn from `seed`, then any `params` given
/// override them. Ranks 2-5, suits 1-3, 1 or 2 rounds, raises 1-4 chips, cap 1-3, a
/// seeded showdown table two times in three, and independent cards one time in four.
pub fn generate(params: &Params) -> Result<Rules, String> {
    let seed: u64 = params.number("seed", 1)?;
    let draw = |what: u64, n: u64| mix(&[seed, what, 0x5167]) % n;
    let rounds = 1 + draw(3, 2) as u8;
    let rules = Rules {
        ranks: 2 + draw(1, 4) as u8,
        suits: 1 + draw(2, 3) as u8,
        rounds,
        bets: (0..rounds as u64).map(|r| 1 + draw(10 + r, 4) as u32).collect(),
        cap: 1 + draw(4, 3) as u8,
        ante: 1,
        independent: draw(5, 4) == 0,
        table: if draw(6, 3) < 2 { Some(mix(&[seed, 7])) } else { None },
    };
    let mut rules = rules;
    // two rounds need a public card: a 2-card deck dealt without replacement can't
    if rules.check().is_err() {
        rules.suits += 1;
    }
    rules.with(params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{KuhnPoker, Leduc};
    use crate::lab::tree::{Evaluator, GameTree};

    fn nash_conv(tree: &GameTree) -> f64 {
        Evaluator::new(tree).exploitability(&tree.uniform()).nash_conv()
    }

    #[test]
    fn default_rules_are_the_crates_games() {
        for (ours, theirs, scale) in [
            (GameTree::from_game("kuhn:3", &Poker::new(Rules::kuhn(3)), 1), GameTree::from_game("kuhn", &KuhnPoker::new(), 1), 1.0),
            (GameTree::from_game("leduc:", &Poker::new(Rules::leduc()), 1), GameTree::from_game("leduc", &Leduc::new(), 1), 1.0),
        ] {
            assert_eq!((ours.nodes.len(), ours.infosets(), ours.num_actions()), (theirs.nodes.len(), theirs.infosets(), theirs.num_actions()), "{}", ours.name);
            assert!((nash_conv(&ours) - scale * nash_conv(&theirs)).abs() < 1e-9, "{}", ours.name);
        }
    }

    #[test]
    fn knobs_change_the_game() {
        let base = GameTree::from_game("", &Poker::new(Rules::leduc()), 1);
        let more = |params: &str| {
            let rules = Rules::leduc().with(&Params::parse(params).unwrap()).unwrap();
            GameTree::from_game("", &Poker::new(rules), 1)
        };
        assert!(more("ranks=4").infosets() > base.infosets());
        assert!(more("cap=3").infosets() > base.infosets());
        assert_eq!(more("suits=3").infosets(), base.infosets());
        assert!(more("suits=3").nodes.len() > base.nodes.len());
        assert_eq!(more("bets=1-1").nodes.len(), base.nodes.len());
        assert!(more("rounds=3").depth() > base.depth());
        assert!(more("table=4").payoff_range() == base.payoff_range());
        assert!(more("independent=1").nodes.len() > base.nodes.len());
    }
}
