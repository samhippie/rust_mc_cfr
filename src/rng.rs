//! A small, fast random number generator for traversals, and sampling from a strategy
//!
//! A thread-local generator (like `rand::thread_rng()`) costs a lookup on every use, and a
//! traversal samples at almost every node, so each `CounterFactualRegret` keeps one of
//! these instead and lends it to `Game::resolve_chance`. (On windows-gnu every thread-local access also goes
//! through a process-wide atomic, which stops training from scaling across threads.)

/// xoshiro256++ (Blackman & Vigna), seeded from the standard library's random hash keys
#[derive(Clone, Debug)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    /// A generator seeded from the operating system's randomness
    ///
    /// `RandomState` draws its keys from the OS once per thread and changes them on every
    /// call, so generators made one after another differ.
    pub fn new() -> FastRng {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(0x5eed);
        FastRng::from_seed(h.finish())
    }

    /// A generator whose output is fixed by `seed`
    pub fn from_seed(seed: u64) -> FastRng {
        // splitmix64 spreads the seed over the state, which must not be all zero
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        FastRng { s: [next(), next(), next(), next()] }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1)
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    /// Uniform in [0, 1)
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in 0..n, for n up to 2^32
    pub fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0 && n as u64 <= 1 << 32);
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }

    /// A fair coin
    pub fn coin(&mut self) -> bool {
        self.next_u64() >> 63 == 1
    }

    /// A uniformly chosen item, or None if there are none
    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() { None } else { Some(&items[self.below(items.len())]) }
    }

    /// Picks an index with probability proportional to `weights` (which need not sum to 1)
    ///
    /// # Panics
    /// If `weights` is empty
    pub fn sample_index(&mut self, weights: &[f32]) -> usize {
        let total: f32 = weights.iter().sum();
        let mut x = self.next_f32() * total;
        let mut last = weights.len() - 1;
        for (i, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                if x < w {
                    return i;
                }
                x -= w;
                last = i;
            }
        }
        // rounding left x just past the end: the last action that can be picked
        last
    }
}

impl Default for FastRng {
    fn default() -> FastRng {
        FastRng::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_in_proportion() {
        let mut rng = FastRng::from_seed(1);
        let mut counts = [0u32; 4];
        for _ in 0..100_000 {
            counts[rng.sample_index(&[0.5, 0.0, 0.25, 0.25])] += 1;
        }
        assert_eq!(counts[1], 0);
        assert!((counts[0] as f64 / 100_000.0 - 0.5).abs() < 0.01, "{:?}", counts);
        assert!((counts[2] as f64 / 100_000.0 - 0.25).abs() < 0.01, "{:?}", counts);
    }

    #[test]
    fn never_picks_a_zero_weight() {
        let mut rng = FastRng::from_seed(2);
        for _ in 0..10_000 {
            assert_eq!(rng.sample_index(&[0.0, 1.0, 0.0]), 1);
        }
    }

    #[test]
    fn floats_stay_in_range() {
        let mut rng = FastRng::from_seed(3);
        for _ in 0..100_000 {
            let x = rng.next_f32();
            assert!((0.0..1.0).contains(&x));
            let y = rng.next_f64();
            assert!((0.0..1.0).contains(&y));
        }
    }

    #[test]
    fn new_generators_differ() {
        assert_ne!(FastRng::new().next_u64(), FastRng::new().next_u64());
    }

    #[test]
    fn below_covers_the_range() {
        let mut rng = FastRng::from_seed(4);
        let mut counts = [0u32; 7];
        for _ in 0..70_000 {
            counts[rng.below(7)] += 1;
        }
        assert!(counts.iter().all(|&c| (9_000..11_000).contains(&c)), "{:?}", counts);
    }
}
