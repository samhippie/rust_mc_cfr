//! A compact in-memory store: each infoset's values live packed in big chunks rather than in
//! a `Vec` of their own
//!
//! An entry is the infoset hash and one word in a hash map (where its values start, and how
//! many there are), plus its values in the shard's chunks: f32 or f64, with the iteration of
//! its last update in front when the discounts need it. Regrets in f32 with Linear CFR cost
//! about 26 + 4 * (actions + 1) bytes an infoset, against about 160 for `SharedRegretProvider`'s
//! `Vec<f64>` per entry.
//!
//! Sums that collect many small additions want f64: an f32 at 10^7 can't represent +0.5, so
//! an average-strategy sum at an infoset visited 10^8 times would stop changing. Regrets are
//! fine in f32: regret matching only needs the positive ones to a few digits, and those are
//! small next to the infoset's visit count.

use std::error;
use std::sync::{Arc, Mutex};

use crate::game::Player;
use crate::regret::regret_provider::*;

/// Locks per player
pub(crate) const NUM_LOCKS: usize = 256;

/// Words in a shard's first chunk; each later chunk doubles, up to LAST_CHUNK. An entry
/// never spans two chunks.
const FIRST_CHUNK: usize = 1 << 12;
/// The biggest chunk: 1 MB of u32s, 2 MB of u64s. Chunks this size skip the Windows heap
/// (anything over about 512 KB is mapped directly), which matters for a store that frees
/// gigabytes at a time: the disk store's buffer, after each flush. Freed in 128 KB pieces,
/// they left the heap's free lists so long that every later allocation crawled, and
/// training slowed to a few cores.
const LAST_CHUNK: usize = 1 << 18;

/// Most actions an infoset can have here (the count is kept in 8 bits)
pub const MAX_ACTIONS: usize = 255;

/// How a value is kept in a shard's chunks: f32 bits in a `u32`, or f64 bits in a `u64`.
/// The iteration of the last update, when kept, takes one word too.
pub trait Word: Copy + Default + Send + 'static {
    fn value(self) -> f64;
    fn from_value(v: f64) -> Self;
    fn iteration(self) -> i32;
    fn from_iteration(i: i32) -> Self;
}

impl Word for u32 {
    fn value(self) -> f64 {
        f32::from_bits(self) as f64
    }
    fn from_value(v: f64) -> Self {
        (v as f32).to_bits()
    }
    fn iteration(self) -> i32 {
        self as i32
    }
    fn from_iteration(i: i32) -> Self {
        i as u32
    }
}

impl Word for u64 {
    fn value(self) -> f64 {
        f64::from_bits(self)
    }
    fn from_value(v: f64) -> Self {
        v.to_bits()
    }
    fn iteration(self) -> i32 {
        self as u32 as i32
    }
    fn from_iteration(i: i32) -> Self {
        i as u32 as u64
    }
}

/// One shard: infoset hash -> (chunk << 32 | position << 8 | actions), and the chunks the
/// values live in
pub(crate) struct Shard<W: Word> {
    index: KeyMap<u64>,
    chunks: Vec<Box<[W]>>,
    /// Words used in the last chunk, and in the ones before it
    used: usize,
    filled: usize,
    /// Whether each entry starts with the iteration of its last update
    header: bool,
}

impl<W: Word> Shard<W> {
    pub(crate) fn new(header: bool) -> Shard<W> {
        Shard { index: KeyMap::default(), chunks: vec![], used: 0, filled: 0, header }
    }

    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    /// Roughly the bytes this shard holds: the map at its current capacity, and the words
    /// used in the chunks (the unused end of the last chunk is reserved, but untouched pages
    /// of a big allocation cost no RAM)
    pub(crate) fn bytes(&self) -> usize {
        self.index.capacity() * 20 + (self.filled + self.used) * size_of::<W>()
    }

    /// (chunk, position, length) of an entry
    fn words(&self, entry: u64) -> (usize, usize, usize) {
        let chunk = (entry >> 32) as usize;
        let at = (entry >> 8 & 0xff_ffff) as usize;
        let len = (entry & 0xff) as usize + self.header as usize;
        (chunk, at, len)
    }

    fn slice(&self, entry: u64) -> &[W] {
        let (chunk, at, len) = self.words(entry);
        &self.chunks[chunk][at..at + len]
    }

    fn slice_mut(&mut self, entry: u64) -> &mut [W] {
        let (chunk, at, len) = self.words(entry);
        &mut self.chunks[chunk][at..at + len]
    }

    /// Room for a new entry of `actions` values, zeroed
    fn allocate(&mut self, actions: usize) -> u64 {
        assert!(actions <= MAX_ACTIONS, "an infoset with {} actions; the compact store takes at most {}", actions, MAX_ACTIONS);
        let len = actions + self.header as usize;
        if self.chunks.last().is_none_or(|c| self.used + len > c.len()) {
            let size = (FIRST_CHUNK << self.chunks.len().min(16)).min(LAST_CHUNK);
            self.chunks.push(vec![W::default(); size].into_boxed_slice());
            self.filled += self.used;
            self.used = 0;
        }
        let (chunk, at) = (self.chunks.len() - 1, self.used);
        self.used += len;
        assert!(chunk < 1 << 32, "compact store shard full");
        (chunk as u64) << 32 | (at as u64) << 8 | actions as u64
    }

    /// The infoset's values as f32s into `out`; false (and `out` empty) if it has none
    pub(crate) fn get(&self, key: u64, out: &mut Vec<f32>) -> bool {
        out.clear();
        match self.index.get(&key) {
            Some(&entry) => {
                let words = self.slice(entry);
                out.extend(words[self.header as usize..].iter().map(|w| w.value() as f32));
                true
            }
            None => false,
        }
    }

    /// The infoset's values, if it has any
    pub(crate) fn values(&self, key: u64) -> Option<impl Iterator<Item = f64> + '_> {
        let entry = *self.index.get(&key)?;
        Some(self.slice(entry)[self.header as usize..].iter().map(|w| w.value()))
    }

    /// `RegretConfig::apply_delta` on the infoset's values (created at zero if it's new);
    /// returns whether it was new
    pub(crate) fn apply(&mut self, config: &RegretConfig, key: u64, delta: &[f32], iteration: i32) -> bool {
        let (entry, new) = match self.index.get(&key) {
            Some(&e) => (e, false),
            None => {
                let e = self.allocate(delta.len());
                self.index.insert(key, e);
                if self.header {
                    self.slice_mut(e)[0] = W::from_iteration(iteration);
                }
                (e, true)
            }
        };
        let header = self.header as usize;
        let words = self.slice_mut(entry);
        let last = if header == 1 { words[0].iteration() } else { iteration };
        let values = &mut words[header..];
        let n = values.len().min(delta.len());
        let mut buffer = [0.0f64; 32];
        let mut heap;
        let stored: &mut [f64] = if n <= buffer.len() {
            &mut buffer[..n]
        } else {
            heap = vec![0.0; n];
            &mut heap
        };
        for (s, w) in stored.iter_mut().zip(values.iter()) {
            *s = w.value();
        }
        config.apply_delta(stored, last, &delta[..n], iteration);
        for (w, s) in values.iter_mut().zip(stored.iter()) {
            *w = W::from_value(*s);
        }
        if header == 1 {
            // deltas from other threads can arrive slightly out of order
            words[0] = W::from_iteration(last.max(iteration));
        }
        new
    }

    /// Every entry, sorted by key: (key, values)
    pub(crate) fn sorted(&self) -> Vec<(u64, &[W])> {
        let mut entries: Vec<(u64, &[W])> = self.index.iter()
            .map(|(&k, &e)| (k, &self.slice(e)[self.header as usize..]))
            .collect();
        entries.sort_unstable_by_key(|e| e.0);
        entries
    }
}

/// Whether a table with `config` needs each entry's last update: only to catch up on
/// discounts it missed
pub(crate) fn needs_iteration(config: &RegretConfig) -> bool {
    !config.is_strategy && (config.alpha.is_some() || config.beta.is_some())
}

/// Keeps each lock on its own cache lines
#[repr(align(128))]
pub(crate) struct Padded<T>(pub(crate) T);

/// Which shard holds an infoset: P1's shards, then P2's. Bits 32..40 of the mixed hash, as
/// the map indexes buckets with the low bits and tags them with the top 7.
pub(crate) fn shard_index(player: Player, infoset_hash: u64) -> usize {
    let lock = (mix64(infoset_hash) >> 32) as usize % NUM_LOCKS;
    match player {
        Player::P1 => lock,
        Player::P2 => NUM_LOCKS + lock,
    }
}

struct Table<W: Word> {
    shards: Vec<Padded<Mutex<Shard<W>>>>,
    config: RegretConfig,
}

/// A store every handler reads and writes directly, split over many locks like
/// `SharedRegretProvider`, keeping values compactly (see the module docs): f32 values with
/// `W = u32`, f64 with `W = u64`
pub struct CompactRegretProvider<W: Word = u32> {
    table: Arc<Table<W>>,
}

impl<W: Word> CompactRegretProvider<W> {
    pub fn new(config: &RegretConfig) -> CompactRegretProvider<W> {
        CompactRegretProvider { table: new_table(config) }
    }
}

fn new_table<W: Word>(config: &RegretConfig) -> Arc<Table<W>> {
    let header = needs_iteration(config);
    Arc::new(Table {
        shards: (0..2 * NUM_LOCKS).map(|_| Padded(Mutex::new(Shard::new(header)))).collect(),
        config: config.clone(),
    })
}

impl<W: Word> RegretProvider for CompactRegretProvider<W> {
    /// Replaces the table, so call this before handing out handlers
    fn set_config(&mut self, config: &RegretConfig) {
        self.table = new_table(config);
    }

    fn get_handler(&mut self) -> Box<dyn RegretHandler> {
        Box::new(CompactRegretHandler { table: self.table.clone() })
    }

    fn run(&mut self) {
        //nothing to do: handlers access the table directly
    }
}

pub struct CompactRegretHandler<W: Word> {
    table: Arc<Table<W>>,
}

impl<W: Word> RegretHandler for CompactRegretHandler<W> {
    fn get_regret(&self, player: Player, infoset_hash: u64, out: &mut Vec<f32>) -> Result<Lookup, Box<dyn error::Error>> {
        let shard = self.table.shards[shard_index(player, infoset_hash)].0.lock().unwrap();
        Ok(if shard.get(infoset_hash, out) { Lookup::Found } else { Lookup::Unseen })
    }

    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: &[f32], iteration: i32) -> Result<(), Box<dyn error::Error>> {
        //0 or 1 actions, nothing to do
        if regret_delta.len() < 2 {
            return Ok(());
        }
        let mut shard = self.table.shards[shard_index(player, infoset_hash)].0.lock().unwrap();
        shard.apply(&self.table.config, infoset_hash, regret_delta, iteration);
        Ok(())
    }

    fn size(&self) -> Option<usize> {
        Some(self.table.shards.iter().map(|s| s.0.lock().unwrap().len()).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regret::SharedRegretProvider;
    use crate::rng::FastRng;

    /// Random deltas into both stores give the same values (to f32 precision)
    fn matches_shared<W: Word>(config: RegretConfig) {
        let mut compact = CompactRegretProvider::<W>::new(&config);
        let mut shared = SharedRegretProvider::new(&config);
        let (c, s) = (compact.get_handler(), shared.get_handler());
        let mut rng = FastRng::from_seed(3);
        for iteration in 1..2000 {
            let key = rng.below(50) as u64;
            let player = if rng.below(2) == 0 { Player::P1 } else { Player::P2 };
            let n = 2 + key as usize % 4;
            let delta: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            c.send_delta(player, key, &delta, iteration / 3).unwrap();
            s.send_delta(player, key, &delta, iteration / 3).unwrap();
        }
        let (mut a, mut b) = (vec![], vec![]);
        for key in 0..60 {
            for player in [Player::P1, Player::P2] {
                let found = c.get_regret(player, key, &mut a).unwrap();
                assert_eq!(found, s.get_regret(player, key, &mut b).unwrap());
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() <= 1e-4 * y.abs().max(1.0), "{:?} vs {:?}", a, b);
                }
            }
        }
        assert_eq!(c.size(), s.size());
    }

    #[test]
    fn matches_the_shared_store() {
        let mut strategy = RegretConfig::discounted();
        strategy.is_strategy = true;
        for config in [RegretConfig::vanilla(), RegretConfig::linear(), RegretConfig::discounted(), RegretConfig::plus(), strategy] {
            matches_shared::<u32>(config.clone());
            matches_shared::<u64>(config);
        }
    }

    #[test]
    fn entries_fill_chunks_without_spanning_them() {
        let config = RegretConfig::linear();
        let mut shard = Shard::<u32>::new(needs_iteration(&config));
        let delta = [1.0f32; 9];
        for key in 0..20_000u64 {
            shard.apply(&config, key, &delta, 1);
        }
        let mut out = vec![];
        for key in 0..20_000u64 {
            assert!(shard.get(key, &mut out));
            assert_eq!(out, vec![1.0; 9]);
        }
        assert_eq!(shard.len(), 20_000);
        assert_eq!(shard.sorted().len(), 20_000);
    }
}
