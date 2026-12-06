use crate::game::{Game, Player, Infoset};
use crate::regret::{self, Lookup};
use crate::rng::FastRng;

pub struct CounterFactualRegret {
    regret_handler: Option<Box<dyn regret::RegretHandler>>,
    strat_handler: Box<dyn regret::RegretHandler>,

    on_player: Player,

    pub verbose: bool,
    /// The traversal number, counted from 0
    iteration: u64,
    /// Traversals per player that make up one iteration for discounting and averaging
    batch: i32,

    rng: FastRng,
    /// Buffers for each depth of the traversal, kept between traversals so a traversal
    /// doesn't allocate once they have grown
    scratch: Vec<Scratch>,
}

#[derive(Default)]
struct Scratch {
    strategy: Vec<f32>,
    values: Vec<f32>,
}

impl CounterFactualRegret {

    pub fn new(regret_handler: Box<dyn regret::RegretHandler>, strategy_handler: Box<dyn regret::RegretHandler>) -> CounterFactualRegret {
        CounterFactualRegret {
            regret_handler: Some(regret_handler),
            strat_handler: strategy_handler,
            on_player: Player::P1,
            verbose: false,
            iteration: 0,
            batch: 1,
            rng: FastRng::new(),
            scratch: vec![],
        }
    }

    pub fn new_strat_only(strategy_sharder: Box<dyn regret::RegretHandler>) -> CounterFactualRegret {
        CounterFactualRegret {
            regret_handler: None,
            strat_handler: strategy_sharder,

            on_player: Player::P1,

            verbose: false,
            iteration: 0,
            batch: 1,
            rng: FastRng::new(),
            scratch: vec![],
        }
    }

    pub fn set_iteration(&mut self, iteration: u64) {
        self.iteration = iteration;
        self.on_player = if iteration.is_multiple_of(2) {
            Player::P1
        } else {
            Player::P2
        };
    }

    /// One external-sampling MCCFR traversal for `self.on_player`
    ///
    /// The on-player tries every action; the opponent and chance are sampled.
    /// Returns the sampled value of the game for the on-player, or None if the providers closed.
    pub fn search<T>(&mut self, game: T, depth: u32) -> Option<f32>
        where T: Game + Clone
    {
        let mut game = game;
        self.traverse(&mut game, depth)
    }

    /// `search` on a game it may change: a big game is cloned only for the on-player's
    /// extra actions, never moved
    fn traverse<T>(&mut self, game: &mut T, depth: u32) -> Option<f32>
        where T: Game + Clone
    {
        game.resolve_chance(&mut self.rng);
        if self.verbose {
            println!("---------------");
            println!("{}", game);
        }

        if let Some(reward) = game.get_reward() {
            if self.verbose {
                println!("reward {:?}", reward);
            }

            return match self.on_player {
                Player::P1 => Some(reward),
                Player::P2 => Some(-reward),
            }
        }

        let (player, actions) = game.get_turn();
        let infoset = game.get_infoset(player);
        let player_iteration = self.player_iteration();

        // this depth's buffers, put back before returning (or before the opponent's tail call)
        let d = depth as usize;
        if self.scratch.len() <= d {
            self.scratch.resize_with(d + 1, Scratch::default);
        }
        let mut scratch = std::mem::take(&mut self.scratch[d]);

        if player == self.on_player {
            self.get_iter_strategy(player, &infoset, actions.len(), &mut scratch.strategy)?;

            // the last action plays on the game itself rather than a clone
            let last = actions.len().saturating_sub(1);
            scratch.values.clear();
            for (i, action) in actions.iter().enumerate() {
                let reward = if i == last {
                    game.take_turn(player, action);
                    self.traverse(game, depth+1)?
                } else {
                    let mut subgame = game.clone();
                    subgame.take_turn(player, action);
                    self.traverse(&mut subgame, depth+1)?
                };
                scratch.values.push(reward);
            }

            let expected_value: f32 = scratch.strategy.iter().zip(scratch.values.iter())
                .map(|(p, r)| p * r)
                .sum();
            // the values become the regrets
            for r in scratch.values.iter_mut() {
                *r -= expected_value;
            }

            self.regret_handler
                .as_mut()
                .expect("Tried to search in a stategy-only cfr instance")
                .send_delta(player, infoset.hash, &scratch.values, player_iteration)
                .expect("Failed to send regret delta");
            self.scratch[d] = scratch;

            Some(expected_value)

        } else {
            self.get_iter_strategy(player, &infoset, actions.len(), &mut scratch.strategy)?;

            //the opponent's current strategy goes into its average strategy; sampling the
            //opponent's actions already weights this by the opponent's reach probability
            self.strat_handler.send_delta(player, infoset.hash, &scratch.strategy, player_iteration)
                .expect("Failed to update average strategy");

            let action_index = self.rng.sample_index(&scratch.strategy);
            self.scratch[d] = scratch;
            game.take_turn(player, &actions[action_index]);

            self.traverse(game, depth+1)
        }
    }

    /// Groups traversals into iterations of `batch` traversals per player
    ///
    /// Players still alternate every traversal; this only sets how often discounts and
    /// average-strategy weights advance. 1 = every traversal pair is its own iteration.
    pub fn set_batch(&mut self, batch: i32) {
        assert!(batch >= 1, "batch must be at least 1");
        self.batch = batch;
    }

    /// The iteration number for discounting and averaging, counted from 1
    ///
    /// Traversals alternate players, so an iteration is 2 * batch traversals.
    fn player_iteration(&self) -> i32 {
        (self.iteration / (2 * self.batch as u64) + 1).min(i32::MAX as u64) as i32
    }

    pub fn get_avg_strategy(&self,player: Player, infoset: &Infoset, num_actions: usize) -> Option<Vec<f32>> {
        let mut probs = Vec::with_capacity(num_actions);
        CounterFactualRegret::regret_match(&*self.strat_handler, player, infoset, num_actions, &mut probs)?;
        Some(probs)
    }

    /// The average strategy into `out`, which is replaced; None if the provider closed
    pub fn get_avg_strategy_into(&self, player: Player, infoset: &Infoset, num_actions: usize, out: &mut Vec<f32>) -> Option<()> {
        CounterFactualRegret::regret_match(&*self.strat_handler, player, infoset, num_actions, out).map(|_| ())
    }

    /// `get_avg_strategy_into`, also saying whether training ever reached the infoset
    /// (an unseen one plays uniformly at random). Single-action infosets count as seen.
    pub fn get_avg_strategy_seen(&self, player: Player, infoset: &Infoset, num_actions: usize, out: &mut Vec<f32>) -> Option<bool> {
        CounterFactualRegret::regret_match(&*self.strat_handler, player, infoset, num_actions, out)
    }

    fn get_iter_strategy(&self, player: Player, infoset: &Infoset, num_actions: usize, out: &mut Vec<f32>) -> Option<()> {
        let regret_handler = self.regret_handler
            .as_ref()
            .expect("Tried to get iter stategy in a strategy-only cfr instance");
        CounterFactualRegret::regret_match(&**regret_handler, player, infoset, num_actions, out).map(|_| ())
    }

    /// Regret matching into `out`: positive regrets normalised, or uniform if there are none.
    /// Returns whether the infoset had values, or None if the provider closed.
    fn regret_match(regret_handler: &dyn regret::RegretHandler, player: Player, infoset: &Infoset, num_actions: usize, out: &mut Vec<f32>) -> Option<bool>
    {
        //no need to get the regrets if the probs is always 1
        if num_actions == 1 {
            out.clear();
            out.push(1.0);
            return Some(true);
        }

        let lookup = regret_handler.get_regret(player, infoset.hash, out)
            .expect("Failed to get regret");
        if lookup == Lookup::Closed {
            return None;
        }

        let mut regret_sum = 0.0f32;
        for regret in out.iter_mut() {
            // max also turns a NaN into 0
            *regret = regret.max(0.0);
            regret_sum += *regret;
        }

        if regret_sum > 0.0 {
            for regret in out.iter_mut() {
                *regret /= regret_sum;
            }
        } else {
            out.clear();
            out.resize(num_actions, 1.0 / num_actions as f32);
        }
        Some(lookup == Lookup::Found)
    }

}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::regret::{RegretConfig, RegretProvider, SharedRegretProvider};

    fn new_cfr() -> CounterFactualRegret {
        let config = RegretConfig::vanilla();
        let mut regrets = SharedRegretProvider::new(&config);
        let mut strategy = SharedRegretProvider::new(&config);
        CounterFactualRegret::new(regrets.get_handler(), strategy.get_handler())
    }

    #[test]
    fn batching_groups_traversals_into_iterations() {
        let mut cfr = new_cfr();
        cfr.set_iteration(3);
        assert_eq!(cfr.player_iteration(), 2);

        cfr.set_batch(10);
        // traversals 0..19 are iteration 1, 20..39 iteration 2; players still alternate
        cfr.set_iteration(19);
        assert_eq!((cfr.player_iteration(), cfr.on_player), (1, Player::P2));
        cfr.set_iteration(20);
        assert_eq!((cfr.player_iteration(), cfr.on_player), (2, Player::P1));
    }
}
