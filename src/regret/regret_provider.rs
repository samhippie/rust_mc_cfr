use std::error;

use crate::game::Player;

pub struct RegretResponse {
    pub regret: Option<Vec<f32>>,
}

pub struct RegretRequest {
    pub player: Player,
    pub infoset_hash: u64,
    pub handler: usize,
}

pub struct RegretDelta {
    pub player: Player,
    pub infoset_hash: u64,
    pub regret_delta: Vec<f32>,
    pub iteration: i32,
}

pub enum Request {
    ///A request to get the request for a particular state
    Regret(RegretRequest),
    ///A request to add regret
    Delta(RegretDelta),
    ///Closes the provider
    Close,
}

pub enum Response {
    Regret(RegretResponse),
    Closed,
}

/// Interface for getting/setting regret in a regret provider
pub trait RegretHandler : Send {
    fn get_regret(&self, player: Player, infoset_hash: u64) -> Result<Response, Box<dyn error::Error>>;
    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: Vec<f32>, iteration: i32) -> Result<(), Box<dyn error::Error>>;
}

/// How regrets and the average strategy are accumulated
///
/// Discounted CFR (Brown & Sandholm 2019, https://arxiv.org/abs/1809.04040):
/// after iteration t, positive regrets are multiplied by t^alpha / (t^alpha + 1),
/// negative regrets by t^beta / (t^beta + 1), and iteration t's strategy counts with weight t^gamma.
///
/// Discounts are applied lazily: an infoset that wasn't updated for a while catches up on the
/// iterations it missed (at most `MAX_LAZY_DISCOUNTS` of them) the next time it is updated.
/// That makes the discount per iteration, no matter how many threads touch the infoset.
#[derive(Clone, Debug)]
pub struct RegretConfig {
    /// None = never discount positive regrets
    pub alpha: Option<f32>,
    /// None = never discount negative regrets
    pub beta: Option<f32>,
    /// Average strategy weight exponent: 0 = plain average, 1 = linear average
    pub gamma: f32,
    /// Clamp accumulated regret at 0 after every update (regret matching+, as in CFR+)
    pub floor: bool,
    /// True if this accumulates the average strategy instead of regrets
    pub is_strategy: bool,
}

const MAX_LAZY_DISCOUNTS: i32 = 64;

impl Default for RegretConfig {
    fn default() -> Self {
        RegretConfig::vanilla()
    }
}

impl RegretConfig {
    /// Plain (MC)CFR: no discounting, uniform average strategy
    pub fn vanilla() -> RegretConfig {
        RegretConfig { alpha: None, beta: None, gamma: 0.0, floor: false, is_strategy: false }
    }

    /// Linear CFR: iteration t's regrets and strategy weighted by t
    pub fn linear() -> RegretConfig {
        RegretConfig { alpha: Some(1.0), beta: Some(1.0), gamma: 1.0, floor: false, is_strategy: false }
    }

    /// DCFR with the parameters the paper recommends
    pub fn discounted() -> RegretConfig {
        RegretConfig { alpha: Some(1.5), beta: Some(0.0), gamma: 2.0, floor: false, is_strategy: false }
    }

    /// CFR+ style: regrets floored at 0, linear average strategy
    pub fn plus() -> RegretConfig {
        RegretConfig { alpha: None, beta: None, gamma: 1.0, floor: true, is_strategy: false }
    }

    pub fn from_name(name: &str) -> Option<RegretConfig> {
        match name {
            "cfr" | "vanilla" => Some(RegretConfig::vanilla()),
            "linear" | "lcfr" => Some(RegretConfig::linear()),
            "dcfr" | "discounted" => Some(RegretConfig::discounted()),
            "plus" | "cfr+" => Some(RegretConfig::plus()),
            _ => None,
        }
    }

    /// Adds `delta` from iteration `iteration` to `stored`, which was last updated at `last_iteration`
    ///
    /// Iterations are counted from 1.
    pub fn apply_delta(&self, stored: &mut [f64], last_iteration: i32, delta: &[f32], iteration: i32) {
        if self.is_strategy {
            let weight = (iteration.max(1) as f64).powf(self.gamma as f64);
            for (s, d) in stored.iter_mut().zip(delta.iter()) {
                *s += weight * *d as f64;
            }
            return;
        }

        // catch up on the discounts for iterations since the last update
        let first = last_iteration.max(iteration - MAX_LAZY_DISCOUNTS).max(1);
        if self.alpha.is_some() || self.beta.is_some() {
            let (mut pos, mut neg) = (1.0f64, 1.0f64);
            for t in first..iteration {
                let t = t as f64;
                if let Some(alpha) = self.alpha {
                    let ta = t.powf(alpha as f64);
                    pos *= ta / (ta + 1.0);
                }
                if let Some(beta) = self.beta {
                    let tb = t.powf(beta as f64);
                    neg *= tb / (tb + 1.0);
                }
            }
            for s in stored.iter_mut() {
                *s *= if *s > 0.0 { pos } else { neg };
            }
        }

        for (s, d) in stored.iter_mut().zip(delta.iter()) {
            *s += *d as f64;
            if self.floor && *s < 0.0 {
                *s = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vanilla_just_adds() {
        let config = RegretConfig::vanilla();
        let mut r = vec![1.0, -2.0];
        config.apply_delta(&mut r, 1, &[1.0, 1.0], 50);
        assert_eq!(r, vec![2.0, -1.0]);
    }

    #[test]
    fn linear_discount_catches_up() {
        // linear: product of t/(t+1) for t in 2..4 is 2/4
        let config = RegretConfig::linear();
        let mut r = vec![4.0, -4.0];
        config.apply_delta(&mut r, 2, &[0.0, 0.0], 4);
        assert_eq!(r, vec![2.0, -2.0]);
        // same iteration again: no further discount
        config.apply_delta(&mut r, 4, &[1.0, 0.0], 4);
        assert_eq!(r, vec![3.0, -2.0]);
    }

    #[test]
    fn strategy_weighting() {
        let mut config = RegretConfig::discounted();
        config.is_strategy = true;
        let mut s = vec![0.0, 0.0];
        config.apply_delta(&mut s, 0, &[0.5, 0.5], 3);
        assert_eq!(s, vec![4.5, 4.5]);
    }

    #[test]
    fn plus_floors() {
        let config = RegretConfig::plus();
        let mut r = vec![1.0, 1.0];
        config.apply_delta(&mut r, 1, &[-3.0, 1.0], 2);
        assert_eq!(r, vec![0.0, 2.0]);
    }
}

/// Controls a source of regret, giving access through handlers
/// 
/// May run in a thread through run()
pub trait RegretProvider : Send {
    fn set_config(&mut self, config: &RegretConfig);
    fn get_handler(&mut self) -> Box<dyn RegretHandler>;
    fn run(&mut self);
}
/// Sums are stored as f64: at 10^7 an f32 can't even represent +0.5
pub fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}
