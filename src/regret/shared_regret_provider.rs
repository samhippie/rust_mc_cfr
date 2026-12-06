use std::error;
use std::sync::{Arc, Mutex};

use crate::game::Player;
use crate::regret::regret_provider::*;

/// Locks per player
const NUM_LOCKS: usize = 256;

/// infoset hash -> (accumulated values, iteration of the last update)
type Shard = KeyMap<(Vec<f64>, i32)>;

/// Keeps each lock on its own cache lines, so threads taking neighbouring locks don't
/// slow each other down
#[repr(align(128))]
struct Padded<T>(T);

struct Table {
    /// P1's shards, then P2's
    shards: Vec<Padded<Mutex<Shard>>>,
    config: RegretConfig,
}

impl Table {
    fn shard(&self, player: Player, infoset_hash: u64) -> &Mutex<Shard> {
        // Bits 32..40 of the map's own hash: the map indexes buckets with the low bits and
        // tags them with the top 7, so this leaves both spread out within a shard.
        let lock = (mix64(infoset_hash) >> 32) as usize % NUM_LOCKS;
        let base = match player {
            Player::P1 => 0,
            Player::P2 => NUM_LOCKS,
        };
        &self.shards[base + lock].0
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
        shards: (0..2 * NUM_LOCKS).map(|_| Padded(Mutex::new(KeyMap::default()))).collect(),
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
    fn get_regret(&self, player: Player, infoset_hash: u64, out: &mut Vec<f32>) -> Result<Lookup, Box<dyn error::Error>> {
        let shard = self.table.shard(player, infoset_hash).lock().unwrap();
        match shard.get(&infoset_hash) {
            Some((regret, _)) => {
                copy_f32(regret, out);
                Ok(Lookup::Found)
            }
            None => {
                out.clear();
                Ok(Lookup::Unseen)
            }
        }
    }

    fn size(&self) -> Option<usize> {
        Some(self.table.shards.iter().map(|s| s.0.lock().unwrap().len()).sum())
    }

    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: &[f32], iteration: i32) -> Result<(), Box<dyn error::Error>> {
        //0 or 1 actions, nothing to do
        if regret_delta.len() < 2 {
            return Ok(());
        }
        let mut shard = self.table.shard(player, infoset_hash).lock().unwrap();
        let (regret, last_iteration) = shard.entry(infoset_hash)
            .or_insert_with(|| (vec![0.0f64; regret_delta.len()], iteration));
        self.table.config.apply_delta(regret, *last_iteration, regret_delta, iteration);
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
        a.send_delta(Player::P1, 7, &[1.0, 2.0], 1).unwrap();
        b.send_delta(Player::P1, 7, &[1.0, 2.0], 1).unwrap();
        let mut out = vec![9.0];
        assert_eq!(b.get_regret(Player::P1, 7, &mut out).unwrap(), Lookup::Found);
        assert_eq!(out, vec![2.0, 4.0]);
        assert_eq!(a.get_regret(Player::P2, 7, &mut out).unwrap(), Lookup::Unseen);
        assert!(out.is_empty());
    }
}
