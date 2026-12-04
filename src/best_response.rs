//! Exact best response and exploitability, by walking the whole game tree
//!
//! This needs every chance event exposed through `Game::chance_outcomes` (dice rolled inside
//! `take_turn` are invisible here) and perfect recall, so it's for the small benchmark games:
//! Kuhn, Leduc, Liar's dice, One Card Poker, matrix games.
//!
//! Values are in the game's own units (chips for the poker games).
//! NashConv is the sum of both players' best response values; for a two-player zero-sum game
//! it is 0 exactly at a Nash equilibrium. Exploitability here is NashConv / 2, which is
//! OpenSpiel's convention.

use std::collections::{BTreeMap, HashMap};

use crate::game::{Game, Infoset, Player};

/// A strategy profile: (player, infoset, number of actions) -> action probabilities
pub type Strategy<'a> = dyn FnMut(Player, &Infoset, usize) -> Vec<f32> + 'a;

pub struct Exploitability {
    /// What each player gets by best responding to the other's strategy
    pub best_response_values: (f64, f64),
    /// Expected value of the profile itself, for P1
    pub profile_value: f64,
}

impl Exploitability {
    pub fn nash_conv(&self) -> f64 {
        self.best_response_values.0 + self.best_response_values.1
    }

    pub fn exploitability(&self) -> f64 {
        self.nash_conv() / 2.0
    }
}

/// Computes both best responses to `strategy`
pub fn exploitability<G: Game + Clone>(root: &G, strategy: &mut Strategy) -> Exploitability {
    let mut cache = StrategyCache::new(strategy);
    let p1 = BestResponse::new(Player::P1, &mut cache).value_from(root);
    let p2 = BestResponse::new(Player::P2, &mut cache).value_from(root);
    let profile_value = profile_value(root, &mut cache);
    Exploitability { best_response_values: (p1, p2), profile_value }
}

/// Looks each infoset's strategy up once
struct StrategyCache<'s, 'a> {
    strategy: &'s mut Strategy<'a>,
    cache: HashMap<(bool, u64), Vec<f64>>,
}

impl<'s, 'a> StrategyCache<'s, 'a> {
    fn new(strategy: &'s mut Strategy<'a>) -> Self {
        StrategyCache { strategy, cache: HashMap::new() }
    }

    fn get<G: Game>(&mut self, game: &G, player: Player, num_actions: usize) -> Vec<f64> {
        let infoset = game.get_infoset(player);
        let strategy = &mut self.strategy;
        self.cache.entry((player == Player::P1, infoset.hash))
            .or_insert_with(|| {
                let probs = strategy(player, &infoset, num_actions);
                assert_eq!(probs.len(), num_actions, "Strategy has the wrong number of actions");
                probs.into_iter().map(|p| p as f64).collect()
            })
            .clone()
    }
}

fn profile_value<G: Game + Clone>(game: &G, cache: &mut StrategyCache) -> f64 {
    if let Some(outcomes) = game.chance_outcomes() {
        return outcomes.iter().map(|(g, p)| p * profile_value(g, cache)).sum();
    }
    if let Some(reward) = game.get_reward() {
        return reward as f64;
    }
    let (player, actions) = game.get_turn();
    let probs = cache.get(game, player, actions.len());
    let mut value = 0.0;
    for (action, p) in actions.iter().zip(probs) {
        if p > 0.0 {
            let mut child = game.clone();
            child.take_turn(player, action);
            value += p * profile_value(&child, cache);
        }
    }
    value
}

struct BestResponse<'c, 's, 'a, G> {
    br_player: Player,
    cache: &'c mut StrategyCache<'s, 'a>,
    /// For each of the best responder's infosets, its histories and how likely chance and
    /// the opponent are to reach them
    histories: HashMap<u64, Vec<(G, f64)>>,
    best_actions: HashMap<u64, usize>,
}

impl<'c, 's, 'a, G: Game + Clone> BestResponse<'c, 's, 'a, G> {
    fn new(br_player: Player, cache: &'c mut StrategyCache<'s, 'a>) -> Self {
        BestResponse { br_player, cache, histories: HashMap::new(), best_actions: HashMap::new() }
    }

    fn value_from(mut self, root: &G) -> f64 {
        self.collect(root, 1.0);
        self.value(root)
    }

    /// Records every history of the best responder's infosets, with its opponent and chance reach
    fn collect(&mut self, game: &G, reach: f64) {
        if let Some(outcomes) = game.chance_outcomes() {
            for (g, p) in outcomes.iter() {
                self.collect(g, reach * p);
            }
            return;
        }
        if game.get_reward().is_some() {
            return;
        }
        let (player, actions) = game.get_turn();
        let probs = if player == self.br_player {
            let infoset = game.get_infoset(player);
            self.histories.entry(infoset.hash).or_insert_with(Vec::new).push((game.clone(), reach));
            vec![1.0; actions.len()]
        } else {
            self.cache.get(game, player, actions.len())
        };
        for (action, p) in actions.iter().zip(probs) {
            if p > 0.0 {
                let mut child = game.clone();
                child.take_turn(player, action);
                self.collect(&child, reach * p);
            }
        }
    }

    /// Value of the state for the best responder, playing its best response
    fn value(&mut self, game: &G) -> f64 {
        if let Some(outcomes) = game.chance_outcomes() {
            return outcomes.iter().map(|(g, p)| p * self.value(g)).sum();
        }
        if let Some(reward) = game.get_reward() {
            let reward = reward as f64;
            return if self.br_player == Player::P1 { reward } else { -reward };
        }
        let (player, actions) = game.get_turn();
        if player == self.br_player {
            let best = self.best_action(game.get_infoset(player).hash);
            let mut child = game.clone();
            child.take_turn(player, &actions[best]);
            self.value(&child)
        } else {
            let probs = self.cache.get(game, player, actions.len());
            let mut value = 0.0;
            for (action, p) in actions.iter().zip(probs) {
                if p > 0.0 {
                    let mut child = game.clone();
                    child.take_turn(player, action);
                    value += p * self.value(&child);
                }
            }
            value
        }
    }

    /// The action that does best summed over every history in the infoset
    ///
    /// Deeper infosets get decided first through the recursion, which is fine with perfect recall.
    fn best_action(&mut self, infoset_hash: u64) -> usize {
        if let Some(&best) = self.best_actions.get(&infoset_hash) {
            return best;
        }
        let histories = self.histories.get(&infoset_hash)
            .expect("Reached a best-response infoset that wasn't collected")
            .clone();
        let (_, actions) = histories[0].0.get_turn();
        let mut totals = vec![0.0; actions.len()];
        for (game, reach) in histories.iter() {
            let (_, game_actions) = game.get_turn();
            assert_eq!(game_actions.len(), actions.len(), "Histories in an infoset have different actions");
            for (i, action) in game_actions.iter().enumerate() {
                let mut child = game.clone();
                child.take_turn(self.br_player, action);
                totals[i] += reach * self.value(&child);
            }
        }
        let mut best = 0;
        for i in 1..totals.len() {
            if totals[i] > totals[best] {
                best = i;
            }
        }
        self.best_actions.insert(infoset_hash, best);
        best
    }
}

/// One infoset, for printing strategies
pub struct InfosetInfo {
    pub player: Player,
    pub infoset: Infoset,
    pub label: String,
    pub actions: Vec<String>,
}

/// Lists every infoset in the game (with chance fully expanded), sorted by label
pub fn list_infosets<G: Game + Clone>(root: &G) -> Vec<InfosetInfo> {
    fn walk<G: Game + Clone>(game: &G, seen: &mut BTreeMap<(String, u64), InfosetInfo>) {
        if let Some(outcomes) = game.chance_outcomes() {
            for (g, _) in outcomes.iter() {
                walk(g, seen);
            }
            return;
        }
        if game.get_reward().is_some() {
            return;
        }
        let (player, actions) = game.get_turn();
        let infoset = game.get_infoset(player);
        let label = game.get_summary_string(player);
        seen.entry((label.clone(), infoset.hash)).or_insert_with(|| InfosetInfo {
            player,
            infoset: Infoset { hash: infoset.hash },
            label,
            actions: actions.iter().map(|a| format!("{}", a)).collect(),
        });
        for action in actions.iter() {
            let mut child = game.clone();
            child.take_turn(player, action);
            walk(&child, seen);
        }
    }

    let mut seen = BTreeMap::new();
    walk(root, &mut seen);
    seen.into_iter().map(|(_, info)| info).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{KuhnPoker, Leduc, MatrixGame};
    use crate::game::KuhnAction::{Bet, Pass};

    fn uniform(_: Player, _: &Infoset, n: usize) -> Vec<f32> {
        vec![1.0 / n as f32; n]
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-5, "{} != {}", a, b);
    }

    // Reference values are from OpenSpiel's python/algorithms/exploitability_test.py

    #[test]
    fn kuhn_uniform() {
        let result = exploitability(&KuhnPoker::new(), &mut uniform);
        assert_close(result.nash_conv(), 0.9166666666666666);
    }

    #[test]
    fn leduc_uniform() {
        let result = exploitability(&Leduc::new(), &mut uniform);
        assert_close(result.nash_conv(), 4.7472222222222);
    }

    #[test]
    fn kuhn_nash_equilibrium() {
        // The alpha = 0 member of Kuhn's equilibrium family: (card, history) -> P(bet)
        let mut table = HashMap::new();
        let p_bet = [
            (0, vec![], 0.0), (1, vec![], 0.0), (2, vec![], 0.0),
            (0, vec![Pass, Bet], 0.0), (1, vec![Pass, Bet], 1.0 / 3.0), (2, vec![Pass, Bet], 1.0),
            (0, vec![Pass], 1.0 / 3.0), (1, vec![Pass], 0.0), (2, vec![Pass], 1.0),
            (0, vec![Bet], 0.0), (1, vec![Bet], 1.0 / 3.0), (2, vec![Bet], 1.0),
        ];
        for (card, history, p) in p_bet.iter() {
            let card: u8 = *card;
            table.insert(Infoset::new((card, history)).hash, *p as f32);
        }
        let mut strategy = |_: Player, infoset: &Infoset, _: usize| {
            let p = table[&infoset.hash];
            vec![1.0 - p, p]
        };
        let result = exploitability(&KuhnPoker::new(), &mut strategy);
        assert_close(result.nash_conv(), 0.0);
        assert_close(result.profile_value, -1.0 / 18.0);
    }

    #[test]
    fn rock_paper_scissors() {
        let game = MatrixGame::new_rock_paper_scissors();
        assert_close(exploitability(&game, &mut uniform).nash_conv(), 0.0);
        // always rock loses 1 to always paper, for each player
        let mut rock = |_: Player, _: &Infoset, _: usize| vec![1.0, 0.0, 0.0];
        assert_close(exploitability(&game, &mut rock).nash_conv(), 2.0);
    }

    #[test]
    fn lists_kuhn_infosets() {
        assert_eq!(list_infosets(&KuhnPoker::new()).len(), 12);
        assert_eq!(list_infosets(&Leduc::new()).len(), 288);
        assert_eq!(list_infosets(&crate::game::OneCardPoker::new()).len(), 104);
        assert_eq!(list_infosets(&crate::game::LiarsDice::new()).len(), 24_576);
    }
}
