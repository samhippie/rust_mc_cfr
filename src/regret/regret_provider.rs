use std::error;

use crate::game::Player;
use super::discount;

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
    ///Closes the provider (nothing sends it yet: provider threads run until the process exits)
    #[allow(dead_code)]
    Close,
}

/// The channel store's reply to a `Request::Regret`
pub enum Response {
    Regret(RegretResponse),
    Closed,
}

/// What `RegretHandler::get_regret` found
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lookup {
    /// The infoset's values are in the buffer
    Found,
    /// Nothing was ever added for this infoset; the buffer is empty
    Unseen,
    /// The provider has shut down
    Closed,
}

/// Interface for getting/setting regret in a regret provider
///
/// Both calls work on the caller's buffers, so a traversal that reuses its buffers
/// doesn't allocate (the channel store still copies values into its messages).
pub trait RegretHandler : Send {
    /// Replaces the contents of `out` with the infoset's accumulated values
    fn get_regret(&self, player: Player, infoset_hash: u64, out: &mut Vec<f32>) -> Result<Lookup, Box<dyn error::Error>>;
    /// Adds `regret_delta`, from `iteration` (counted from 1), to the infoset's values
    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: &[f32], iteration: i32) -> Result<(), Box<dyn error::Error>>;

    /// How many infosets (both players) the store holds, if it can tell without asking
    /// another thread
    fn size(&self) -> Option<usize> {
        None
    }
}

/// How regrets and the average strategy are accumulated
///
/// Discounted CFR (Brown & Sandholm 2019, https://arxiv.org/abs/1809.04040):
/// after iteration t, positive regrets are multiplied by t^alpha / (t^alpha + 1),
/// negative regrets by t^beta / (t^beta + 1), and iteration t's strategy counts with weight t^gamma.
///
/// Discounts are applied lazily: an infoset that wasn't updated for a while catches up on
/// every iteration it missed the next time it is updated (`discount::product`). That makes
/// the discount per iteration, no matter how many threads touch the infoset.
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

    /// PCFR+'s discounts and floor (Farina, Kroer & Sandholm 2021): floored, quadratic
    /// averaging. The prediction itself is `full_width::FullWidth::predictive`.
    pub fn predictive_plus() -> RegretConfig {
        RegretConfig { alpha: None, beta: None, gamma: 2.0, floor: true, is_strategy: false }
    }

    /// PDCFR+'s discounts and floor (Xu et al. 2024), for `FullWidth::predictive`
    pub fn predictive_discounted_plus() -> RegretConfig {
        RegretConfig { alpha: Some(2.3), beta: None, gamma: 5.0, floor: true, is_strategy: false }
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
            let weight = Power::new(self.gamma).of(iteration.max(1) as f64);
            for (s, d) in stored.iter_mut().zip(delta.iter()) {
                *s += weight * *d as f64;
            }
            return;
        }

        // catch up on the discounts for the iterations since the last update
        if (self.alpha.is_some() || self.beta.is_some()) && last_iteration < iteration {
            let (first, now) = (last_iteration.max(1) as u64, iteration.max(1) as u64);
            let pos = self.alpha.map_or(1.0, |a| discount::product(a as f64, first, now));
            let neg = self.beta.map_or(1.0, |b| discount::product(b as f64, first, now));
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

/// Raising to a fixed exponent: `Power::new(e).of(t)` is `t^e` for t >= 1
///
/// The exponents DCFR uses are whole or half numbers (the paper's grid: gamma 1, 2, 3...),
/// which take integer powers and at most one square root. That's several times quicker
/// than `powf`, which every average-strategy update would call (and which is especially
/// slow in the GNU toolchain's libm, as is `powi`, which mingw implements with `pow`).
#[derive(Clone, Copy)]
enum Power {
    /// t^(k/2)
    Halves(i32),
    Float(f64),
}

impl Power {
    fn new(e: f32) -> Power {
        let twice = e * 2.0;
        if twice == twice.round() && twice.abs() <= 64.0 {
            Power::Halves(twice as i32)
        } else {
            Power::Float(e as f64)
        }
    }

    fn of(self, t: f64) -> f64 {
        match self {
            Power::Halves(k) => {
                let whole = int_pow(t, k.div_euclid(2));
                if k.rem_euclid(2) == 1 { whole * t.sqrt() } else { whole }
            }
            Power::Float(e) => t.powf(e),
        }
    }
}

/// `t^k` by squaring
fn int_pow(t: f64, k: i32) -> f64 {
    let (mut result, mut base, mut n) = (1.0, t, k.unsigned_abs());
    while n > 0 {
        if n & 1 == 1 {
            result *= base;
        }
        base *= base;
        n >>= 1;
    }
    if k < 0 { 1.0 / result } else { result }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow_matches_powf() {
        for &e in [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, -0.5, -1.5, 0.3, 2.7].iter() {
            for &t in [1.0f64, 2.0, 3.0, 17.0, 1000.0, 123_456.0].iter() {
                let want = t.powf(e as f64);
                let got = Power::new(e).of(t);
                assert!((got - want).abs() <= 1e-12 * want, "{}^{}: {} vs {}", t, e, got, want);
            }
        }
    }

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

    /// However long the gap: nothing is left at an early iteration's weight
    #[test]
    fn discounts_catch_up_over_long_gaps() {
        let mut r = vec![8.0, -8.0];
        RegretConfig::linear().apply_delta(&mut r, 1000, &[0.0, 0.0], 4000);
        assert_eq!(r, vec![2.0, -2.0]);
        // DCFR: negative regrets halve every iteration; positive ones shrink by the
        // product of t^1.5 / (t^1.5 + 1)
        let mut r = vec![1.0, -1.0];
        RegretConfig::discounted().apply_delta(&mut r, 100, &[0.0, 0.0], 300);
        let want: f64 = (100..300).map(|t| { let w = (t as f64).powf(1.5); w / (w + 1.0) }).product();
        assert!((r[0] - want).abs() < 1e-12, "{} vs {}", r[0], want);
        assert_eq!(r[1], -(0.5f64.powi(200)));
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

/// Replaces the contents of `out` with `values` as f32s
pub fn copy_f32(values: &[f64], out: &mut Vec<f32>) {
    out.clear();
    out.extend(values.iter().map(|&v| v as f32));
}

/// Hashes the stores' keys, which are already hashes (`Infoset::hash`), with one cheap mix
///
/// SipHash, `HashMap`'s default, costs far more and protects against attacks that don't
/// apply here. The mix still spreads keys that aren't well mixed, like small integers.
#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = mix64(self.0.rotate_left(8) ^ b as u64);
        }
    }

    fn write_u64(&mut self, key: u64) {
        self.0 = mix64(self.0 ^ key);
    }
}

/// A map from infoset hash to its values, hashed with `KeyHasher`
pub type KeyMap<V> = std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<KeyHasher>>;

/// MurmurHash3's 64-bit finaliser: every input bit affects every output bit
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}
