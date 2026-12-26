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
//! With `turn=0` (topic 71) a match doesn't count under the standard rule: the public card is
//! dealt and shown as always, but the higher private card wins, so it can't turn the winner.
//! Infosets see ranks only, so suits only change the deal's odds.
//!
//! Hints (topic 05's precision dial): with `hint2=A`, right after the deal a chance node
//! gives P2 a noisy signal of P1's rank, the true rank with probability A and each other
//! rank with probability (1 - A) / (ranks - 1), seen by P2 only; `hint1=A` gives P1 one of
//! P2's rank the same way, dealt after P2's. A = 1 / ranks says nothing (the same game with
//! P2's infosets split), A = 1 shows the rank. Outcomes of probability 0 are left out.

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
    /// The accuracy of the hint each player gets of the other's rank (`hint1`, `hint2`), if any
    pub hints: [Option<f64>; 2],
    /// Whether a match with a public card counts at the showdown (`turn=0`: no)
    pub turn: bool,
}

impl Rules {
    pub fn kuhn(ranks: u8) -> Rules {
        Rules { ranks, suits: 1, rounds: 1, bets: vec![1], cap: 1, ante: 1, independent: false, table: None, hints: [None, None], turn: true }
    }

    pub fn leduc() -> Rules {
        Rules { ranks: 3, suits: 2, rounds: 2, bets: vec![2, 4], cap: 2, ante: 1, independent: false, table: None, hints: [None, None], turn: true }
    }

    /// Changes the rules by `key=value` parameters: ranks, suits, rounds, bets (sizes
    /// joined by `-`; the last repeats), cap, ante, independent (0 or 1), table (a seed),
    /// hint1 and hint2 (accuracies in [0, 1]), turn (0 or 1; 0 not with a table)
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
        self.turn = match params.number("turn", self.turn as u8)? {
            0 => false,
            1 => true,
            other => return Err(format!("turn is 0 or 1, not {}", other)),
        };
        if !self.turn && self.table.is_some() {
            return Err(String::from("turn=0 is for the standard showdown, not for a strength table"));
        }
        for (i, key) in ["hint1", "hint2"].into_iter().enumerate() {
            if params.text(key).is_some() {
                let a: f64 = params.number(key, 0.0)?;
                if !(0.0..=1.0).contains(&a) {
                    return Err(format!("{}: the accuracy must be in [0, 1]", key));
                }
                self.hints[i] = Some(a);
            }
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
    /// The hint each player got (of the other's rank), once dealt
    hint: [Option<u8>; 2],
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
            hint: [None, None],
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

    /// The player whose hint is due (P2's first), if the rules give one not yet dealt
    fn hint_due(&self) -> Option<usize> {
        self.cards?;
        [1, 0].into_iter().find(|&i| self.rules.hints[i].is_some() && self.hint[i].is_none())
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
                let matches = if rules.turn { public.iter().filter(|&&r| r == private).count() as u64 } else { 0 };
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
        assert!(self.cards.is_some() && self.hint_due().is_none() && !self.needs_public_card(), "Tried to move at a chance node");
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
        if self.rules.hints == [None, None] {
            return Infoset::new((self.rules.rank(*player.lens(&cards)), public, &self.histories));
        }
        let hint = self.hint[if player == Player::P1 { 0 } else { 1 }];
        Infoset::new((self.rules.rank(*player.lens(&cards)), hint, public, &self.histories))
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
        } else if let Some(i) = self.hint_due() {
            // player i gets a noisy signal of the other's rank
            let (c1, c2) = self.cards.unwrap();
            let truth = self.rules.rank(if i == 1 { c1 } else { c2 });
            let ranks = self.rules.ranks;
            let accuracy = self.rules.hints[i].unwrap();
            let other = if ranks > 1 { (1.0 - accuracy) / (ranks - 1) as f64 } else { 0.0 };
            Some((0..ranks).filter_map(|s| {
                let p = if ranks == 1 { 1.0 } else if s == truth { accuracy } else { other };
                (p > 0.0).then(|| {
                    let mut game = self.clone();
                    game.hint[i] = Some(s);
                    (game, p)
                })
            }).collect())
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
        if self.hint != [None, None] {
            write!(f, "hints {:?}, ", self.hint)?;
        }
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
        hints: [None, None],
        turn: true,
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

    /// A hint that says nothing splits the receiver's infosets and changes no best response
    /// to uniform play; a sure hint is worth what `refine` showing the deal is worth; the
    /// receiver's best response to uniform play rises with the accuracy
    #[test]
    fn hints_are_signals_of_the_other_rank() {
        use crate::lab::games::build;
        let count = |t: &GameTree, p: u8| t.info_player.iter().filter(|&&q| q == p).count();
        let br = |t: &GameTree, p: u8| Evaluator::new(t).best_response(p, &t.uniform());
        for base in ["leduc:", "kuhn:", "signal:seed=12", "leduc:bets=2-2"] {
            let plain = build(base, 1).unwrap();
            let ranks = match base { "kuhn:" => 3.0, "signal:seed=12" => generate(&Params::parse("seed=12").unwrap()).unwrap().ranks as f64, _ => 3.0 };
            let with = |key: &str| build(&format!("{}{}{}", base, if base.ends_with(':') { "" } else { ":" }, key), 1).unwrap();
            for (key, receiver) in [("hint2", 1u8), ("hint1", 0u8)] {
                let none = with(&format!("{}={}", key, 1.0 / ranks));
                assert_eq!(count(&none, receiver), ranks as usize * count(&plain, receiver), "{} {}", base, key);
                assert_eq!(count(&none, 1 - receiver), count(&plain, 1 - receiver), "{} {}", base, key);
                for p in [0, 1] {
                    assert!((br(&none, p) - br(&plain, p)).abs() < 1e-9, "{} {} P{}", base, key, p + 1);
                }
                // a sure hint: as good as seeing the other's card (refine shows the whole deal)
                let sure = with(&format!("{}=1", key));
                let shown = build(&format!("{}+refine:{}:0:c1", base, receiver + 1), 1).unwrap();
                assert!((br(&sure, receiver) - br(&shown, receiver)).abs() < 1e-9, "{} {}", base, key);
                assert!((br(&sure, 1 - receiver) - br(&plain, 1 - receiver)).abs() < 1e-9, "{} {}", base, key);
                let mut last = br(&none, receiver);
                for a in [0.5, 0.7, 0.9, 1.0] {
                    let t = with(&format!("{}={}", key, a));
                    let now = br(&t, receiver);
                    assert!(now >= last - 1e-9, "{} {}={}", base, key, a);
                    last = now;
                }
                // (in Kuhn, P1's best reply to uniform play is the same whatever P2 holds)
                if base != "kuhn:" || receiver == 1 {
                    assert!(last > br(&none, receiver) + 1e-6, "{} {}", base, key);
                }
            }
            // both hints at once, both sure: each sees the other's rank
            let both = with("hint1=1:hint2=1");
            let open = build(&format!("{}+refine:1:0:c1+refine:2:0:c1", base), 1).unwrap();
            for p in [0, 1] {
                assert!((br(&both, p) - br(&open, p)).abs() < 1e-9, "{} both P{}", base, p + 1);
            }
        }
        assert!(build("leduc:hint2=1.5", 1).is_err());
        assert!(build("leduc:hint2=x", 1).is_err());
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

    /// `turn=0`: the same nodes, chances and infosets, and another payoff at exactly the
    /// showdowns where the public card matches the lower private card
    #[test]
    fn turn_changes_only_the_showdowns_it_should() {
        fn compare(real: &Poker, blank: &Poker, seen: &mut [usize; 3]) {
            assert_eq!(real.get_reward().is_some(), blank.get_reward().is_some());
            if let (Some(r), Some(b)) = (real.get_reward(), blank.get_reward()) {
                let rank = |c: u8| real.rules.rank(c);
                let (c1, c2) = real.cards.map(|(a, b)| (rank(a), rank(b))).unwrap();
                let turns = real.folded.is_none() && c1 != c2 && real.public.iter().any(|&c| rank(c) == c1.min(c2));
                if turns { assert_eq!(r, -b) } else { assert_eq!(r, b) }
                if real.folded.is_none() {
                    seen[0] += 1;
                    seen[1] += turns as usize;
                    seen[2] += (b == 0.0) as usize;
                }
            } else if let (Some(r), Some(b)) = (real.chance_outcomes(), blank.chance_outcomes()) {
                assert_eq!(r.len(), b.len());
                for ((r, p), (b, q)) in r.iter().zip(&b) {
                    assert_eq!(p, q);
                    compare(r, b, seen);
                }
            } else {
                let (player, actions) = real.get_turn();
                assert_eq!((player, &actions), (blank.get_turn().0, &blank.get_turn().1));
                assert_eq!(real.get_infoset(player).hash, blank.get_infoset(player).hash);
                for a in &actions {
                    let (mut r, mut b) = (real.clone(), blank.clone());
                    r.take_turn(player, a);
                    b.take_turn(player, a);
                    compare(&r, &b, seen);
                }
            }
        }
        for params in ["ranks=4:cap=1", "", "suits=3:cap=1"] {
            let game = |more: &str| Poker::new(Rules::leduc().with(&Params::parse(&format!("{}{}", params, more)).unwrap()).unwrap());
            let mut seen = [0; 3];
            compare(&game(":turn=1"), &game(":turn=0"), &mut seen);
            // with two suits an equal pair leaves no third card of its rank: a seventh of four ranks' showdowns are split, and a seventh turned
            if params == "ranks=4:cap=1" {
                assert_eq!((seen[0], seen[0]), (7 * seen[1], 7 * seen[2]));
            }
            assert!(seen[1] > 0);
        }
        let parse = |p: &str| Params::parse(p).unwrap();
        assert_eq!(Rules::leduc().with(&parse("turn=1")).unwrap(), Rules::leduc());
        for bad in ["turn=0:table=4", "turn=2", "turn=x"] {
            assert!(Rules::leduc().with(&parse(bad)).is_err(), "{}", bad);
        }
        let tabled = (1..100).find(|s| generate(&parse(&format!("seed={}", s))).unwrap().table.is_some()).unwrap();
        assert!(generate(&parse(&format!("seed={}:turn=0", tabled))).is_err());
    }
}
