use std::collections::HashMap;
use std::error;
use std::sync::{Arc, Mutex};

use crate::game::Player;
use crate::regret::regret_provider::*;

const NUM_LOCKS: usize = 256;

/// (accumulated values, iteration of the last update), for each player
type Shard = (HashMap<u64, (Vec<f64>, i32)>, HashMap<u64, (Vec<f64>, i32)>);

struct Table {
    shards: Vec<Mutex<Shard>>,
    config: RegretConfig,
}

impl Table {
    fn shard(&self, infoset_hash: u64) -> &Mutex<Shard> {
        // the map inside each shard hashes the key again, so any bits will do here
        &self.shards[(infoset_hash >> 32) as usize % self.shards.len()]
    }
}

/// Regret provider backed by an in-memory table that every handler reads and writes directly
///
/// The table is split over many mutexes keyed by infoset hash, so threads rarely wait on each other.
/// Unlike `HashRegretProvider`, there's no provider thread: `run()` returns immediately.
pub struct SharedRegretProvider {
    table: Arc<Table>,
}

impl SharedRegretProvider {
    pub fn new(config: &RegretConfig) -> SharedRegretProvider {
        SharedRegretProvider { table: new_table(config) }
    }
}

fn new_table(config: &RegretConfig) -> Arc<Table> {
    Arc::new(Table {
        shards: (0..NUM_LOCKS).map(|_| Mutex::new((HashMap::new(), HashMap::new()))).collect(),
        config: config.clone(),
    })
}

impl RegretProvider for SharedRegretProvider {
    /// Replaces the table, so call this before handing out handlers
    fn set_config(&mut self, config: &RegretConfig) {
        self.table = new_table(config);
    }

    fn get_handler(&mut self) -> Box<dyn RegretHandler> {
        Box::new(SharedRegretHandler { table: self.table.clone() })
    }

    fn run(&mut self) {
        //nothing to do: handlers access the table directly
    }
}

pub struct SharedRegretHandler {
    table: Arc<Table>,
}

impl RegretHandler for SharedRegretHandler {
    fn get_regret(&self, player: Player, infoset_hash: u64) -> Result<Response, Box<dyn error::Error>> {
        let shard = self.table.shard(infoset_hash).lock().unwrap();
        let regret = player.lens(&shard).get(&infoset_hash).map(|(regret, _)| to_f32(regret));
        Ok(Response::Regret(RegretResponse { regret }))
    }

    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: Vec<f32>, iteration: i32) -> Result<(), Box<dyn error::Error>> {
        //0 or 1 actions, nothing to do
        if regret_delta.len() < 2 {
            return Ok(());
        }
        let mut shard = self.table.shard(infoset_hash).lock().unwrap();
        let (regret, last_iteration) = player.lens_mut(&mut shard).entry(infoset_hash)
            .or_insert_with(|| (vec![0.0f64; regret_delta.len()], iteration));
        self.table.config.apply_delta(regret, *last_iteration, &regret_delta, iteration);
        //deltas from other threads can arrive slightly out of order
        *last_iteration = (*last_iteration).max(iteration);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_across_handlers() {
        let mut provider = SharedRegretProvider::new(&RegretConfig::vanilla());
        let a = provider.get_handler();
        let b = provider.get_handler();
        a.send_delta(Player::P1, 7, vec![1.0, 2.0], 1).unwrap();
        b.send_delta(Player::P1, 7, vec![1.0, 2.0], 1).unwrap();
        match b.get_regret(Player::P1, 7).unwrap() {
            Response::Regret(r) => assert_eq!(r.regret, Some(vec![2.0, 4.0])),
            Response::Closed => panic!("closed"),
        }
        match a.get_regret(Player::P2, 7).unwrap() {
            Response::Regret(r) => assert_eq!(r.regret, None),
            Response::Closed => panic!("closed"),
        }
    }
}
