use std::error;

use crate::regret::regret_provider::{RegretProvider, RegretHandler, Lookup};
use crate::game::Player;

/// Combines several regret providers into a single regret handler
/// 
/// This is useful for using spreading regrets across multiple regret providers
/// on separate threads without the providers needing to coordinate
pub struct RegretSharder {
    regret_handlers: Vec<Box<dyn RegretHandler>>,
}

impl RegretSharder {
    pub fn new(regret_providers: &mut Vec<Box<dyn RegretProvider>>) -> RegretSharder {
        let regret_handlers = regret_providers.iter_mut()
            .map(|provider| provider.get_handler())
            .collect();

        RegretSharder {
            regret_handlers,
        }
    }
}

impl RegretSharder {
    fn handler(&self, infoset_hash: u64) -> &dyn RegretHandler {
        // the shared store is always a single provider: skip the division
        let n = self.regret_handlers.len();
        let index = if n == 1 { 0 } else { (infoset_hash % n as u64) as usize };
        &*self.regret_handlers[index]
    }
}

impl RegretHandler for RegretSharder {
    fn get_regret(&self, player: Player, infoset_hash: u64, out: &mut Vec<f32>) -> Result<Lookup, Box<dyn error::Error>> {
        self.handler(infoset_hash).get_regret(player, infoset_hash, out)
    }

    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: &[f32], iteration: i32) -> Result<(), Box<dyn error::Error>> {
        self.handler(infoset_hash).send_delta(player, infoset_hash, regret_delta, iteration)
    }

    fn size(&self) -> Option<usize> {
        self.regret_handlers.iter().map(|h| h.size()).sum()
    }

}