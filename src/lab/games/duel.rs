//! The simultaneous-move duel generator: hidden types, simultaneous choices, chance
//! transitions, and a score at a stage limit
//!
//! Each player draws a hidden type (0..types, uniformly). A shared resource stands at a
//! level in 0..levels, starting in the middle. Each stage both players choose one of
//! `actions` at once (P1 first, P2 not seeing it), and then the level moves up one (P1's
//! way), down one or stays, with probabilities from a seeded table of the two actions and
//! the two types. Both see the new level, and with `see=1` each other's choices. After
//! `stages` stages P1's payoff is the level's place on [-1, 1]; within `draw` of 0 it is 0.
//!
//! The table: the level moves at all with probability 1 - `stay`, and up rather than down
//! with probability sigmoid(`spread` * M[a1][a2] + `edge` * (t1 - t2)), M seeded normal.
//! A small spread makes the actions nearly equal in value; `edge` is how much the hidden
//! types matter.

use std::fmt::{Display, Formatter};
use std::sync::Arc;

use super::Params;
use crate::game::{Game, Infoset, Player};
use crate::lab::tree::{gaussian, mix};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Choice(pub u8);

impl Display for Choice {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rules {
    pub stages: u8,
    pub actions: u8,
    pub types: u8,
    pub levels: u8,
    pub see: bool,
    pub draw: f64,
    pub stay: f64,
    pub spread: f64,
    pub edge: f64,
    pub seed: u64,
}

impl Rules {
    /// Rules drawn from `seed`, then any `params` given override them: stages 1-3,
    /// actions 2-3, types 1-3, levels 3-7, choices seen half the time, a draw band of 0
    /// to 0.3, stay 0 to 0.4, spread 0.1 to 3 (log-uniform), edge 0 to 1
    pub fn generate(params: &Params) -> Result<Rules, String> {
        let seed: u64 = params.number("seed", 1)?;
        let u = |what: u64| crate::lab::tree::uniform(&[seed, what, 0xd0e1]);
        let pick = |what: u64, n: u64| mix(&[seed, what, 0xd0e1]) % n;
        let rules = Rules {
            stages: params.number("stages", 1 + pick(1, 3) as u8)?,
            actions: params.number("actions", 2 + pick(2, 2) as u8)?,
            types: params.number("types", 1 + pick(3, 3) as u8)?,
            levels: params.number("levels", 3 + pick(4, 5) as u8)?,
            see: params.number("see", pick(5, 2) as u8)? == 1,
            draw: params.number("draw", (u(6) * 10.0).floor() * 0.03)?,
            stay: params.number("stay", (u(7) * 10.0).floor() * 0.04)?,
            spread: params.number("spread", 0.1 * 30f64.powf(u(8)))?,
            edge: params.number("edge", u(9))?,
            seed,
        };
        if rules.stages < 1 || rules.actions < 1 || rules.types < 1 || rules.levels < 2 || !(0.0..1.0).contains(&rules.stay) {
            return Err(String::from("duel: stages, actions and types at least 1, levels at least 2, stay in [0, 1)"));
        }
        let size = (rules.types as f64).powi(2) * (3.0 * (rules.actions as f64).powi(2)).powi(rules.stages as i32);
        if size > 5e6 {
            return Err(format!("duel: about {:.0} terminals is too many", size));
        }
        Ok(rules)
    }

    /// The chance of moving up, down and staying
    fn moves(&self, a1: u8, a2: u8, t1: u8, t2: u8) -> [f64; 3] {
        let m = gaussian(&[self.seed, a1 as u64, a2 as u64, 0x7ab1e]);
        let up = 1.0 / (1.0 + (-(self.spread * m + self.edge * (t1 as f64 - t2 as f64))).exp());
        [(1.0 - self.stay) * up, (1.0 - self.stay) * (1.0 - up), self.stay]
    }
}

#[derive(Clone, Debug)]
pub struct Duel {
    rules: Arc<Rules>,
    types: Option<(u8, u8)>,
    level: u8,
    /// The levels after each stage
    levels: Vec<u8>,
    choices: (Vec<u8>, Vec<u8>),
    pending: Option<u8>,
    /// Both have chosen this stage; the level moves next
    moving: bool,
}

impl Duel {
    pub fn new(rules: Rules) -> Duel {
        let level = (rules.levels - 1) / 2;
        Duel { rules: Arc::new(rules), types: None, level, levels: vec![], choices: (vec![], vec![]), pending: None, moving: false }
    }
}

impl Game for Duel {
    type Action = Choice;

    fn get_turn(&self) -> (Player, Vec<Choice>) {
        let player = if self.pending.is_none() { Player::P1 } else { Player::P2 };
        (player, (0..self.rules.actions).map(Choice).collect())
    }

    fn take_turn(&mut self, player: Player, action: &Choice) {
        assert!(self.types.is_some() && !self.moving, "Tried to move at a chance node");
        match (player, self.pending) {
            (Player::P1, None) => self.pending = Some(action.0),
            (Player::P2, Some(first)) => {
                self.choices.0.push(first);
                self.choices.1.push(action.0);
                self.pending = None;
                self.moving = true;
            }
            _ => panic!("Tried to take turn with wrong player"),
        }
    }

    fn get_reward(&self) -> Option<f32> {
        if self.levels.len() < self.rules.stages as usize {
            return None;
        }
        let place = 2.0 * self.level as f64 / (self.rules.levels - 1) as f64 - 1.0;
        Some(if place.abs() <= self.rules.draw { 0.0 } else { place as f32 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let types = self.types.expect("No infoset before the types are drawn");
        let (own, theirs) = if player == Player::P1 { (&self.choices.0, &self.choices.1) } else { (&self.choices.1, &self.choices.0) };
        let seen: &[u8] = if self.rules.see { theirs } else { &[] };
        Infoset::new((*player.lens(&types), &self.levels, own, seen))
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        let rules = &self.rules;
        if self.types.is_none() {
            let p = 1.0 / (rules.types as f64).powi(2);
            let mut out = vec![];
            for t1 in 0..rules.types {
                for t2 in 0..rules.types {
                    out.push((Duel { types: Some((t1, t2)), ..self.clone() }, p));
                }
            }
            return Some(out);
        }
        if !self.moving {
            return None;
        }
        let (t1, t2) = self.types.unwrap();
        let moves = rules.moves(*self.choices.0.last().unwrap(), *self.choices.1.last().unwrap(), t1, t2);
        // the same next level from two moves (at the ends) is one outcome
        let mut out: Vec<(Self, f64)> = vec![];
        for (k, p) in moves.into_iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            let level = match k {
                0 => (self.level + 1).min(rules.levels - 1),
                1 => self.level.saturating_sub(1),
                _ => self.level,
            };
            if let Some(o) = out.iter_mut().find(|o| o.0.level == level) {
                o.1 += p;
                continue;
            }
            let mut next = self.clone();
            next.level = level;
            next.levels.push(level);
            next.moving = false;
            out.push((next, p));
        }
        Some(out)
    }
}

impl Display for Duel {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "types {:?}, levels {:?}, choices {:?} / {:?}", self.types, self.levels, self.choices.0, self.choices.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::tree::{Evaluator, GameTree};

    fn duel(params: &str) -> GameTree {
        GameTree::from_game(params, &Duel::new(Rules::generate(&Params::parse(params).unwrap()).unwrap()), 1)
    }

    #[test]
    fn knobs() {
        let base = "seed=3:stages=2:actions=2:types=2:levels=5:see=0:draw=0:stay=0.2:spread=1:edge=0.5";
        let tree = duel(base);
        // P1 sees its type, the levels so far and its own choices: 2 types x (1 + 2 x 3 level/choice pairs)
        let p1 = tree.info_player.iter().filter(|&&p| p == 0).count();
        assert_eq!(p1, 2 * (1 + 2 * 3));
        // seeing the other's choices splits P1's second-stage infosets by them
        let seeing = duel(&base.replace("see=0", "see=1"));
        assert_eq!(seeing.info_player.iter().filter(|&&p| p == 0).count(), 2 * (1 + 4 * 3));
        // a draw band turns the middle levels into draws
        let drawn = duel(&base.replace("draw=0", "draw=0.5"));
        assert!(drawn.nodes.iter().all(|n| n.num_edges > 0 || n.value == 0.0 || n.value.abs() == 1.0));
        // without types or action effects the game is even
        let even = duel(&base.replace("spread=1", "spread=0").replace("edge=0.5", "edge=0"));
        assert!(Evaluator::new(&even).profile_value(&even.uniform()).abs() < 1e-6);
    }
}
