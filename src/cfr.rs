use rand::distributions::Distribution;
use crate::game::{Game, Player, Infoset};
use crate::regret;

pub struct CounterFactualRegret {
    //regret_handler: Option<Box<dyn regret::RegretHandler>>,
    //strat_handler: Box<dyn regret::RegretHandler>,
    regret_handler: Option<Box<dyn regret::RegretHandler>>,
    strat_handler: Box<dyn regret::RegretHandler>,

    on_player: Player,

    pub verbose: bool,
    iteration: i32,
    /// Traversals per player that make up one iteration for discounting and averaging
    batch: i32,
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
        }
    }

    pub fn set_iteration(&mut self, iteration: i32) {
        self.iteration = iteration;
        self.on_player = if iteration % 2 == 0 {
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
        let mut game = game.sample_chance();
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
                Player::P2 => Some(-1.0 * reward),
            }
        }

        let (player, actions) = game.get_turn();
        let infoset = game.get_infoset(player);
        if player == self.on_player {
            let probs = self.get_iter_strategy(player, &infoset, actions.len())?;

            let mut rewards = vec![];
            for action in actions.into_iter() {
                let mut subgame = game.clone();
                subgame.take_turn(player, &action);
                let reward = self.search(subgame, depth+1);
                let reward = reward?;
                rewards.push(reward);
            }

            let expected_value: f32 = probs.iter().zip(rewards.iter())
                .map(|(p, r)| p * r)
                .sum();
            let regrets = rewards.into_iter().map(|r| r - expected_value).collect();

            let player_iteration = self.player_iteration();
            self.regret_handler
                .as_mut()
                .expect("Tried to search in a stategy-only cfr instance")
                .send_delta(player, infoset.hash, regrets, player_iteration)
                .expect("Failed to send regret delta");

            Some(expected_value)

        } else {
            let probs = self.get_iter_strategy(player, &infoset, actions.len())?;
            let sampler = rand::distributions::WeightedIndex::new(&probs).unwrap();

            //the opponent's current strategy goes into its average strategy; sampling the
            //opponent's actions already weights this by the opponent's reach probability
            self.strat_handler.send_delta(player, infoset.hash, probs, self.player_iteration())
                .expect("Failed to update average strategy");

            let action_index = sampler.sample(&mut rand::thread_rng());
            let action = &actions[action_index];
            game.take_turn(player, action);

            self.search(game, depth+1)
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
        self.iteration / (2 * self.batch) + 1
    }

    pub fn get_avg_strategy(&self,player: Player, infoset: &Infoset, num_actions: usize) -> Option<Vec<f32>> {
        CounterFactualRegret::regret_match(&self.strat_handler, player, infoset, num_actions)
    }

    fn get_iter_strategy(&mut self, player: Player, infoset: &Infoset, num_actions: usize) -> Option<Vec<f32>> {
        let regret_handler = self.regret_handler
            .as_mut()
            .expect("Tried to get iter stategy in a strategy-only cfr instance");
        CounterFactualRegret::regret_match(&regret_handler, player, infoset, num_actions)
    }

    fn regret_match(regret_handler: &Box<dyn regret::RegretHandler>, player: Player, infoset: &Infoset, num_actions: usize) -> Option<Vec<f32>>
    {
        //no need to get the regrets if the probs is always 1
        if num_actions == 1 {
            return Some(vec![1.0]);
        }

        let regret_response = regret_handler.get_regret(player, infoset.hash)
            .expect("Failed to get regret");

        let regrets = match regret_response {
            regret::Response::Regret(regret_response) => regret_response.regret,
            regret::Response::Closed => return None
        };

        let regrets = match regrets {
            Some(regret) => regret,
            None => vec![0.0; num_actions],
        };

        let pos_regrets: Vec<f32> = regrets.iter().map(|&regret| {
            if regret > 0.0 {
                regret as f32
            } else {
                0.0
            }
        }).collect();

        let regret_sum: f32 = pos_regrets.iter().sum();

        if regret_sum > 0.0 {
            let probs = pos_regrets.into_iter().map(|regret| {
                regret / regret_sum
            }).collect();
            Some(probs)
        } else {
            let num = num_actions as f32;
            let probs = vec![1.0 / num; num_actions];
            Some(probs)
        }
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
