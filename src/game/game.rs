use std::fmt;

use crate::rng::FastRng;
use std::hash::{Hash, Hasher};

#[derive(PartialEq, Copy, Clone, Debug, Hash)]
pub enum Player {
    P1,
    P2,
}

impl Player {
    /// Gets the opposite player
    pub fn other(self) -> Player {
        match self {
            Player::P1 => Player::P2,
            Player::P2 => Player::P1,
        }
    }

    /// Returns a mutable reference to either member of a 2-tuple
    /// 
    /// This allows you to use tuples for P1 and P2 instead of p1_val, p2_val everywhere
    pub fn lens_mut<'a, T>(&self, tuple: &'a mut (T,T)) -> &'a mut T {
        match self {
            Player::P1 => &mut tuple.0,
            Player::P2 => &mut tuple.1,
        }
    }
    /// Returns a reference to either member of a 2-tuple
    /// 
    /// This allows you to use tuples for P1 and P2 instead of p1_val, p2_val everywhere
    pub fn lens<'a, T>(&self, tuple: &'a (T,T)) -> &'a T {
        match self {
            Player::P1 => &tuple.0,
            Player::P2 => &tuple.1,
        }
    }

    /// Returns P1 if the given player matches the current player, P2 otherwise
    /// 
    /// This is for when you want a player to see themself as P1
    pub fn view(self, other: Player) -> Player {
        if self == other {
            Player::P1
        } else {
            Player::P2
        }
    }
}

impl fmt::Display for Player {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Player::P1 => "P1",
            Player::P2 => "P2",
        };
        write!(f, "{}", s)
    }
}

pub struct Infoset {
    pub hash: u64,
}

impl Infoset {
    pub fn new<T: Hash>(infoset: T) -> Infoset {
        let mut hasher = InfosetHasher::default();
        infoset.hash(&mut hasher);
        let hash = hasher.finish();

        Infoset {
            hash,
        }
    }
}

/// The hasher behind `Infoset::new`: a few cycles a word, where SipHash takes dozens
///
/// The hash is the infoset's identity in the stores, so it still has to keep distinct
/// infosets apart: each word goes through a step that is one-to-one in both the state and
/// the word (xor, multiply by an odd constant, xorshift), and the end is fully mixed.
/// Not meant to resist inputs crafted to collide, which SipHash's keys are for.
pub struct InfosetHasher(u64);

impl Default for InfosetHasher {
    fn default() -> InfosetHasher {
        InfosetHasher(0x243f_6a88_85a3_08d3)
    }
}

impl InfosetHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        let x = (self.0 ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = x ^ (x >> 29);
    }
}

impl Hasher for InfosetHasher {
    fn finish(&self) -> u64 {
        crate::regret::mix64(self.0)
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
        let rest = chunks.remainder();
        // the length tells "ab" from "ab\0" in the last, zero-padded word
        let mut word = [0u8; 8];
        word[..rest.len()].copy_from_slice(rest);
        self.add(u64::from_le_bytes(word) ^ ((rest.len() as u64) << 59));
    }

    fn write_u8(&mut self, i: u8) { self.add(i as u64) }
    fn write_u16(&mut self, i: u16) { self.add(i as u64) }
    fn write_u32(&mut self, i: u32) { self.add(i as u64) }
    fn write_u64(&mut self, i: u64) { self.add(i) }
    fn write_usize(&mut self, i: usize) { self.add(i as u64) }
    fn write_i8(&mut self, i: i8) { self.add(i as u64) }
    fn write_i16(&mut self, i: i16) { self.add(i as u64) }
    fn write_i32(&mut self, i: i32) { self.add(i as u64) }
    fn write_i64(&mut self, i: i64) { self.add(i as u64) }
    fn write_isize(&mut self, i: isize) { self.add(i as u64) }
}

/// 2 player zero sum game
///
/// Game is over when get_reward returns Some(reward) for player 1
pub trait Game: fmt::Display {

    type Action: fmt::Display + fmt::Debug;

    /// Returns player to move and all legal actions
    fn get_turn(&self) -> (Player, Vec<Self::Action>);

    /// The given player does the given action for their turn
    /// # Panics
    /// This may panic if the player cannot move or the action is invalid
    fn take_turn(&mut self, player: Player, action: &Self::Action);

    /// Returns None if the game is not over
    /// 
    /// Otherwise returns the reward for Player 1
    fn get_reward(&self) -> Option<f32>;

    /// Returns a player's infoset as a vector of hashes
    /// 
    /// Earlier parts of the infoset should come first, so an early infoset
    /// is a prefix of a later infoset
    fn get_infoset(&self, player: Player) -> Infoset;

    /// Returns a human-readable summary of the game for the given player
    fn get_summary_string(&self, _player: Player) -> String {
        String::from("Player summary not available")
    }

    /// If this state is a chance node, returns every outcome with its probability
    ///
    /// Games that roll their dice inside `new()` or `take_turn()` can leave this as `None`,
    /// and sampling algorithms will still work. Exact best response (exploitability) needs
    /// every chance event exposed here, because it has to sum over them.
    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> where Self: Sized {
        None
    }

    /// Resolves chance nodes in place by sampling until a player is to move (or the game is over)
    ///
    /// This is what sampling algorithms call, lending their own generator. The default
    /// samples from `chance_outcomes`; a game with a cheaper way to draw the same
    /// distribution overrides this one (`sample_chance` follows it).
    fn resolve_chance(&mut self, rng: &mut FastRng) where Self: Sized {
        while let Some(mut outcomes) = self.chance_outcomes() {
            let mut x = rng.next_f64();
            let mut pick = outcomes.len() - 1;
            for (i, (_, p)) in outcomes.iter().enumerate() {
                if x < *p {
                    pick = i;
                    break;
                }
                x -= p;
            }
            *self = outcomes.swap_remove(pick).0;
        }
    }

    /// `resolve_chance` on an owned game, with a freshly seeded generator
    fn sample_chance(self) -> Self where Self: Sized {
        let mut game = self;
        game.resolve_chance(&mut FastRng::new());
        game
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn infoset_hashes_keep_small_histories_apart() {
        // every history of up to 4 actions out of 5, with a card and an optional public card
        let mut histories: Vec<Vec<u8>> = vec![vec![]];
        for len in 1..=4 {
            let prev: Vec<Vec<u8>> = histories.iter().filter(|h| h.len() == len - 1).cloned().collect();
            for h in prev {
                for a in 0..5u8 {
                    let mut h = h.clone();
                    h.push(a);
                    histories.push(h);
                }
            }
        }
        let mut seen = HashSet::new();
        let mut n = 0;
        for card in 0..6u8 {
            for public in [None, Some(0u8), Some(1), Some(5)].iter() {
                for h in histories.iter() {
                    assert!(seen.insert(Infoset::new((card, public, h)).hash), "collision at {:?}", (card, public, h));
                    n += 1;
                }
            }
        }
        // a split between two vectors is part of the infoset too
        for h in histories.iter().filter(|h| h.len() == 4) {
            for cut in 0..=4 {
                let parts = [h[..cut].to_vec(), h[cut..].to_vec()];
                assert!(seen.insert(Infoset::new(&parts).hash), "collision at {:?}", parts);
                n += 1;
            }
        }
        assert_eq!(seen.len(), n);
        // strings and byte slices go through `write`
        let words = ["", "a", "a\0", "ab", "abcdefgh", "abcdefgh\0", "abcdefghi"];
        let hashes: HashSet<u64> = words.iter().map(|w| Infoset::new(w).hash).collect();
        assert_eq!(hashes.len(), words.len());
    }
}
