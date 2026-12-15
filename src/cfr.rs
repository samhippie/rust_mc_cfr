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

    sampling: Sampling,

    rng: FastRng,
    /// Buffers for each depth of the traversal, kept between traversals so a traversal
    /// doesn't allocate once they have grown
    scratch: Vec<Scratch>,
}

/// How a traversal samples
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampling {
    /// The on-player tries every action; the opponent and chance are sampled. A
    /// traversal's cost grows exponentially with the on-player's decisions along a path.
    External,
    /// One sampled path per traversal, the on-player exploring with probability `epsilon`
    /// (Lanctot et al. 2009), with importance-weighted regrets and average strategy. A
    /// traversal costs one path, but the weights make updates noisy, and they grow
    /// exponentially with the path's length.
    Outcome { epsilon: f32 },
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
            sampling: Sampling::External,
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
            sampling: Sampling::External,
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

    pub fn set_sampling(&mut self, sampling: Sampling) {
        self.sampling = sampling;
    }

    /// Fixes the traversals' random draws, so a single-threaded run repeats
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = FastRng::from_seed(seed);
    }

    /// One MCCFR traversal for `self.on_player`, sampling as `set_sampling` says
    /// (external sampling by default: the on-player tries every action; the opponent
    /// and chance are sampled).
    /// Returns the sampled value of the game for the on-player, or None if the providers closed.
    pub fn search<T>(&mut self, game: T, depth: u32) -> Option<f32>
        where T: Game + Clone
    {
        let mut game = game;
        match self.sampling {
            Sampling::External => self.traverse(&mut game, depth),
            Sampling::Outcome { epsilon } => self.traverse_outcome(&mut game, depth, epsilon, 1.0).map(|(u, _)| u),
        }
    }

    /// An outcome-sampling traversal. `q` is the probability that the on-player's
    /// sampling chose the path so far. Returns the terminal's value for the on-player and
    /// the on-player's tail ratio: its strategy's probability of the rest of the path over
    /// its sampling's.
    fn traverse_outcome<T>(&mut self, game: &mut T, depth: u32, epsilon: f32, q: f64) -> Option<(f32, f64)>
        where T: Game + Clone
    {
        game.resolve_chance(&mut self.rng);
        if let Some(reward) = game.get_reward() {
            let u = match self.on_player {
                Player::P1 => reward,
                Player::P2 => -reward,
            };
            return Some((u, 1.0));
        }

        let (player, actions) = game.get_turn();
        let infoset = game.get_infoset(player);
        let player_iteration = self.player_iteration();
        let d = depth as usize;
        if self.scratch.len() <= d {
            self.scratch.resize_with(d + 1, Scratch::default);
        }
        let mut scratch = std::mem::take(&mut self.scratch[d]);
        self.get_iter_strategy(player, &infoset, actions.len(), &mut scratch.strategy)?;
        let n = actions.len();

        if player == self.on_player {
            let a = if self.rng.next_f32() < epsilon { self.rng.below(n) } else { self.rng.sample_index(&scratch.strategy) };
            let sigma_a = scratch.strategy[a] as f64;
            let sample_a = epsilon as f64 / n as f64 + (1.0 - epsilon as f64) * sigma_a;
            game.take_turn(player, &actions[a]);
            let (u, rho) = self.traverse_outcome(game, depth + 1, epsilon, q * sample_a)?;
            // the sampled action's counterfactual value, and the infoset's (sigma_a times it);
            // divided by q so the expected update matches external sampling's
            let value_a = u as f64 * rho / sample_a;
            scratch.values.clear();
            scratch.values.extend((0..n).map(|i| {
                let regret = if i == a { value_a * (1.0 - sigma_a) } else { -sigma_a * value_a };
                (regret / q) as f32
            }));
            self.regret_handler
                .as_mut()
                .expect("Tried to search in a stategy-only cfr instance")
                .send_delta(player, infoset.hash, &scratch.values, player_iteration)
                .expect("Failed to send regret delta");
            self.scratch[d] = scratch;
            Some((u, rho * sigma_a / sample_a))
        } else {
            // weighted by 1/q, so the expected update matches external sampling's
            scratch.values.clear();
            scratch.values.extend(scratch.strategy.iter().map(|&p| (p as f64 / q) as f32));
            self.strat_handler.send_delta(player, infoset.hash, &scratch.values, player_iteration)
                .expect("Failed to update average strategy");
            let a = self.rng.sample_index(&scratch.strategy);
            self.scratch[d] = scratch;
            game.take_turn(player, &actions[a]);
            self.traverse_outcome(game, depth + 1, epsilon, q)
        }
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

    fn kuhn_exploitability(sampling: Sampling, traversals: u64) -> f64 {
        let mut cfr = new_cfr();
        cfr.set_sampling(sampling);
        cfr.rng = FastRng::from_seed(7);
        for t in 0..traversals {
            cfr.set_iteration(t);
            cfr.search(crate::game::KuhnPoker::new(), 0);
        }
        let mut strategy = |p: Player, i: &Infoset, n: usize| cfr.get_avg_strategy(p, i, n).unwrap();
        crate::best_response::exploitability(&crate::game::KuhnPoker::new(), &mut strategy).exploitability()
    }

    /// Training never reads the average strategy, so two runs with the same seed and the
    /// same regret store make the same updates: the disk store, flushed and merged along
    /// the way, must end with the in-memory store's average strategy
    #[test]
    fn disk_strategy_store_matches_memory() {
        use crate::regret::{CompactRegretProvider, DiskStrategyProvider};
        let mut config = RegretConfig::linear();
        let dir = std::env::temp_dir().join(format!("rust_mc_cfr-cfr-disk-{}", std::process::id()));
        let train = |strategy: Box<dyn regret::RegretHandler>, flush: &dyn Fn()| {
            let mut regrets = CompactRegretProvider::<u32>::new(&RegretConfig::linear());
            let mut cfr = CounterFactualRegret::new(regrets.get_handler(), strategy);
            cfr.set_sampling(Sampling::Outcome { epsilon: 0.6 });
            cfr.rng = FastRng::from_seed(5);
            for t in 0..400_000 {
                cfr.set_iteration(t);
                cfr.search(crate::game::Leduc::new(), 0);
                if t % 20_000 == 0 {
                    flush();
                }
            }
            cfr
        };
        config.is_strategy = true;
        let mut memory = CompactRegretProvider::<u64>::new(&config);
        let a = train(memory.get_handler(), &|| {});
        let mut disk = DiskStrategyProvider::new(&config, &dir, usize::MAX).unwrap();
        let handler = disk.get_handler();
        let b = train(handler, &|| disk.flush_and_compact().unwrap());
        let mut count = 0;
        for info in crate::best_response::list_infosets(&crate::game::Leduc::new()) {
            let x = a.get_avg_strategy(info.player, &info.infoset, info.actions.len()).unwrap();
            let y = b.get_avg_strategy(info.player, &info.infoset, info.actions.len()).unwrap();
            for (p, q) in x.iter().zip(&y) {
                assert!((p - q).abs() < 1e-5, "{:?} vs {:?}", x, y);
            }
            count += 1;
        }
        assert!(count > 100);
        drop((a, b, disk));
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn both_samplings_converge_on_kuhn() {
        let external = kuhn_exploitability(Sampling::External, 200_000);
        let outcome = kuhn_exploitability(Sampling::Outcome { epsilon: 0.6 }, 1_000_000);
        assert!(external < 0.01, "external sampling: {}", external);
        assert!(outcome < 0.02, "outcome sampling: {}", outcome);
    }
}
