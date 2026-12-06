//! An average-strategy store that keeps most of its sums on disk
//!
//! Training only ever adds to the average strategy; it's read when measuring or playing.
//! So additions collect in a RAM buffer (compact shards, f64, as in `CompactRegretProvider`)
//! that also combines repeated updates to the same infoset. When the buffer passes its
//! budget, the provider's thread (`run`) swaps it for an empty one and writes it out as a
//! sorted run, a file of records in one sequential write. Runs are merged in the background,
//! four of one size into one of the next (size-tiered compaction), so the files stay few
//! and each sum is rewritten only a few times.
//!
//! The strategy's weights don't need the iteration of the last update (iteration t counts
//! t^gamma, applied as it's added), so the sums are additive: an infoset's sum is the sum of
//! what the buffer, a buffer being written, and every run hold for it. A lookup adds them up.
//!
//! A run is split into the same sections as the buffer's shards, each sorted by infoset
//! hash; RAM keeps every 64th record's key and position, so a lookup reads at most one
//! small block per run. Records are the hash (u64), the action count (u8) and the sums as
//! f32: written once from an f64 sum, they don't suffer f32's trouble with adding many
//! small values. Files are deleted when they're closed, at the latest when the process exits.

use std::error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::game::Player;
use crate::regret::compact::{needs_iteration, shard_index, Padded, Shard, MAX_ACTIONS, NUM_LOCKS};
use crate::regret::regret_provider::*;

/// Sections in a run: one per buffer shard
const SECTIONS: usize = 2 * NUM_LOCKS;
/// RAM keeps the key and position of every SPARSE-th record of a run
const SPARSE: usize = 64;
/// Runs of one level merged into one of the next
const FANIN: usize = 4;
/// Sections encoded at once (in parallel) before they're written
const GROUP: usize = 64;
/// Threads that sort, encode and merge sections
const WRITERS: usize = 8;
/// Bytes a section reader reads at once
const READ_AHEAD: usize = 256 << 10;
/// The longest record
const MAX_RECORD: usize = 9 + 4 * MAX_ACTIONS;

/// A run file, deleted when closed
struct Run {
    file: File,
    level: u32,
    sections: Vec<Section>,
    bytes: u64,
    records: u64,
}

/// Where a section is in its run, and every SPARSE-th record's (key, position)
struct Section {
    start: u64,
    end: u64,
    sparse: Vec<(u64, u64)>,
}

/// A section built in memory: its records, and every SPARSE-th record's (key, offset in it)
#[derive(Default)]
struct Encoded {
    bytes: Vec<u8>,
    sparse: Vec<(u64, u64)>,
    records: u64,
}

impl Encoded {
    fn push(&mut self, key: u64, values: impl ExactSizeIterator<Item = f64>) {
        if self.records.is_multiple_of(SPARSE as u64) {
            self.sparse.push((key, self.bytes.len() as u64));
        }
        self.bytes.extend_from_slice(&key.to_le_bytes());
        self.bytes.push(values.len() as u8);
        for v in values {
            self.bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
        self.records += 1;
    }
}

/// One record in `bytes` (which holds at least its header): (key, actions, its length)
fn record_at(bytes: &[u8]) -> (u64, usize, usize) {
    let key = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let n = bytes[8] as usize;
    (key, n, 9 + 4 * n)
}

fn value_at(bytes: &[u8], i: usize) -> f64 {
    f32::from_le_bytes(bytes[9 + 4 * i..13 + 4 * i].try_into().unwrap()) as f64
}

fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, &mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "run file ended early"));
        }
        done += n;
    }
    Ok(())
}

/// A new file in `dir` that's deleted when closed (or, off Windows, at once, so it goes
/// when closed)
fn temporary_file(dir: &Path, name: &str) -> io::Result<File> {
    let path = dir.join(name);
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
        options.custom_flags(FILE_FLAG_DELETE_ON_CLOSE);
    }
    let file = options.open(&path)?;
    #[cfg(not(windows))]
    fs::remove_file(&path)?;
    Ok(file)
}

impl Run {
    /// Writes a run whose section `s` is `encode(s)`, encoding GROUP sections at a time on
    /// WRITERS threads
    fn build(file: File, level: u32, encode: impl Fn(usize) -> Encoded + Sync) -> io::Result<Run> {
        let mut sections = Vec::with_capacity(SECTIONS);
        let mut writer = io::BufWriter::with_capacity(4 << 20, &file);
        let (mut position, mut records) = (0u64, 0u64);
        for group in (0..SECTIONS).step_by(GROUP) {
            let end = (group + GROUP).min(SECTIONS);
            let mut encoded: Vec<Encoded> = (group..end).map(|_| Encoded::default()).collect();
            thread::scope(|scope| {
                for (w, chunk) in encoded.chunks_mut(GROUP.div_ceil(WRITERS)).enumerate() {
                    let encode = &encode;
                    let first = group + w * GROUP.div_ceil(WRITERS);
                    scope.spawn(move || {
                        for (i, e) in chunk.iter_mut().enumerate() {
                            *e = encode(first + i);
                        }
                    });
                }
            });
            for e in encoded {
                writer.write_all(&e.bytes)?;
                let start = position;
                position += e.bytes.len() as u64;
                records += e.records;
                sections.push(Section {
                    start,
                    end: position,
                    sparse: e.sparse.into_iter().map(|(k, at)| (k, start + at)).collect(),
                });
            }
        }
        writer.flush()?;
        drop(writer);
        Ok(Run { file, level, sections, bytes: position, records })
    }

    /// Adds the run's sums for `key` (in section `s`) to `acc`, which is empty until the
    /// first source has the key; returns whether this one had it
    fn add_into(&self, s: usize, key: u64, acc: &mut Vec<f64>, found: bool) -> io::Result<bool> {
        let section = &self.sections[s];
        let i = section.sparse.partition_point(|&(k, _)| k <= key);
        if i == 0 {
            return Ok(false);
        }
        let start = section.sparse[i - 1].1;
        let end = section.sparse.get(i).map_or(section.end, |&(_, at)| at);
        let mut block = vec![0u8; (end - start) as usize];
        read_at(&self.file, &mut block, start)?;
        let mut at = 0;
        while at < block.len() {
            let (k, n, len) = record_at(&block[at..]);
            if k == key {
                let record = &block[at..at + len];
                if found {
                    for (i, a) in acc.iter_mut().enumerate().take(n) {
                        *a += value_at(record, i);
                    }
                } else {
                    acc.clear();
                    acc.extend((0..n).map(|i| value_at(record, i)));
                }
                return Ok(true);
            }
            if k > key {
                break;
            }
            at += len;
        }
        Ok(false)
    }
}

/// Reads one section of a run record by record
struct SectionReader<'a> {
    file: &'a File,
    /// The file position of `buf[0]`, and of the section's end
    position: u64,
    end: u64,
    buf: Vec<u8>,
    at: usize,
}

impl<'a> SectionReader<'a> {
    fn new(run: &'a Run, s: usize) -> SectionReader<'a> {
        let section = &run.sections[s];
        SectionReader { file: &run.file, position: section.start, end: section.end, buf: vec![], at: 0 }
    }

    /// The next record, without taking it
    fn peek(&mut self) -> io::Result<Option<&[u8]>> {
        if self.buf.len() - self.at < MAX_RECORD {
            // move the unread tail to the front and read more after it
            let file_end = self.position + self.buf.len() as u64;
            if file_end < self.end {
                self.buf.drain(..self.at);
                self.position += self.at as u64;
                self.at = 0;
                let more = (READ_AHEAD as u64).min(self.end - file_end) as usize;
                let old = self.buf.len();
                self.buf.resize(old + more, 0);
                read_at(self.file, &mut self.buf[old..], file_end)?;
            }
        }
        if self.at == self.buf.len() {
            return Ok(None);
        }
        let (_, _, len) = record_at(&self.buf[self.at..]);
        Ok(Some(&self.buf[self.at..self.at + len]))
    }

    fn advance(&mut self) {
        let (_, _, len) = record_at(&self.buf[self.at..]);
        self.at += len;
    }
}

/// Merges section `s` of `runs`, adding the sums of records with the same key
fn merge_section(runs: &[Arc<Run>], s: usize) -> io::Result<Encoded> {
    let mut readers: Vec<SectionReader> = runs.iter().map(|r| SectionReader::new(r, s)).collect();
    let mut out = Encoded::default();
    let mut sums: Vec<f64> = Vec::with_capacity(MAX_ACTIONS);
    loop {
        let mut smallest: Option<u64> = None;
        for r in readers.iter_mut() {
            if let Some(record) = r.peek()? {
                let key = record_at(record).0;
                smallest = Some(smallest.map_or(key, |m| m.min(key)));
            }
        }
        let Some(key) = smallest else {
            return Ok(out);
        };
        sums.clear();
        for r in readers.iter_mut() {
            let Some(record) = r.peek()? else { continue };
            let (k, n, _) = record_at(record);
            if k != key {
                continue;
            }
            if sums.is_empty() {
                sums.extend((0..n).map(|i| value_at(record, i)));
            } else {
                for (i, a) in sums.iter_mut().enumerate().take(n) {
                    *a += value_at(record, i);
                }
            }
            r.advance();
        }
        out.push(key, sums.iter().copied());
    }
}

/// The buffers and runs a lookup reads
#[derive(Default)]
struct State {
    /// Buffers taken out of the shards, until their run is written
    frozen: Vec<Arc<Vec<Shard<u64>>>>,
    runs: Vec<Arc<Run>>,
}

struct Inner {
    config: RegretConfig,
    dir: PathBuf,
    /// Flush the buffer when it passes this many bytes
    budget: usize,
    shards: Vec<Padded<Mutex<Shard<u64>>>>,
    state: RwLock<State>,
    next_file: AtomicU64,
    /// Bytes written to run files, ever
    written: AtomicU64,
}

impl Inner {
    fn new_shard(&self) -> Shard<u64> {
        Shard::new(needs_iteration(&self.config))
    }

    fn new_file(&self) -> io::Result<File> {
        let id = self.next_file.fetch_add(1, Ordering::Relaxed);
        temporary_file(&self.dir, &format!("strategy-{}-{}.run", std::process::id(), id))
    }

    fn buffered_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.0.lock().unwrap().bytes()).sum()
    }

    /// Writes the buffer out as a run (level 0)
    fn flush(&self) -> io::Result<()> {
        let frozen = {
            let mut state = self.state.write().unwrap();
            let taken: Vec<Shard<u64>> = self.shards.iter()
                .map(|s| std::mem::replace(&mut *s.0.lock().unwrap(), self.new_shard()))
                .collect();
            let frozen = Arc::new(taken);
            state.frozen.push(frozen.clone());
            frozen
        };
        let run = Run::build(self.new_file()?, 0, |s| {
            let mut e = Encoded::default();
            for (key, values) in frozen[s].sorted() {
                e.push(key, values.iter().map(|&w| f64::from_bits(w)));
            }
            e
        })?;
        self.written.fetch_add(run.bytes, Ordering::Relaxed);
        let mut state = self.state.write().unwrap();
        state.frozen.retain(|f| !Arc::ptr_eq(f, &frozen));
        state.runs.push(Arc::new(run));
        Ok(())
    }

    /// Merges FANIN runs of a level into one of the next, while any level has that many
    fn compact(&self) -> io::Result<()> {
        loop {
            let inputs: Vec<Arc<Run>> = {
                let state = self.state.read().unwrap();
                let Some(level) = (0..64).find(|&l| state.runs.iter().filter(|r| r.level == l).count() >= FANIN) else {
                    return Ok(());
                };
                state.runs.iter().filter(|r| r.level == level).take(FANIN).cloned().collect()
            };
            self.merge(inputs, None)?;
        }
    }

    /// Merges `inputs` into one run of the next level (or `level`)
    fn merge(&self, inputs: Vec<Arc<Run>>, level: Option<u32>) -> io::Result<()> {
        let level = level.unwrap_or_else(|| inputs.iter().map(|r| r.level).max().unwrap_or(0) + 1);
        let failed: Mutex<Option<io::Error>> = Mutex::new(None);
        let run = Run::build(self.new_file()?, level, |s| {
            merge_section(&inputs, s).unwrap_or_else(|e| {
                *failed.lock().unwrap() = Some(e);
                Encoded::default()
            })
        })?;
        if let Some(e) = failed.into_inner().unwrap() {
            return Err(e);
        }
        self.written.fetch_add(run.bytes, Ordering::Relaxed);
        let mut state = self.state.write().unwrap();
        state.runs.retain(|r| !inputs.iter().any(|i| Arc::ptr_eq(r, i)));
        state.runs.push(Arc::new(run));
        Ok(())
    }

    /// The infoset's sums into `out` as f32s; whether any source had it
    fn get(&self, player: Player, key: u64, out: &mut Vec<f32>) -> io::Result<bool> {
        let s = shard_index(player, key);
        let mut acc: Vec<f64> = vec![];
        let mut found = false;
        let add = |values: &mut dyn Iterator<Item = f64>, acc: &mut Vec<f64>, found: &mut bool| {
            if *found {
                for (a, v) in acc.iter_mut().zip(values) {
                    *a += v;
                }
            } else {
                acc.extend(values);
                *found = true;
            }
        };
        let state = self.state.read().unwrap();
        if let Some(mut values) = self.shards[s].0.lock().unwrap().values(key) {
            add(&mut values, &mut acc, &mut found);
        }
        for frozen in &state.frozen {
            if let Some(mut values) = frozen[s].values(key) {
                add(&mut values, &mut acc, &mut found);
            }
        }
        for run in &state.runs {
            found |= run.add_into(s, key, &mut acc, found)?;
        }
        out.clear();
        out.extend(acc.iter().map(|&v| v as f32));
        Ok(found)
    }

    fn describe(&self) -> String {
        let state = self.state.read().unwrap();
        let bytes: u64 = state.runs.iter().map(|r| r.bytes).sum();
        let records: u64 = state.runs.iter().map(|r| r.records).sum();
        let levels: Vec<String> = state.runs.iter().map(|r| r.level.to_string()).collect();
        format!("{} runs (levels {}), {} records, {:.2} GB on disk, {:.2} GB written",
            state.runs.len(), levels.join(" "), records, bytes as f64 / 1e9,
            self.written.load(Ordering::Relaxed) as f64 / 1e9)
    }
}

/// The average-strategy store described in the module docs. `run` is its writer: call it
/// on a thread of its own (it never returns) or nothing goes to disk.
pub struct DiskStrategyProvider {
    inner: Arc<Inner>,
}

impl DiskStrategyProvider {
    /// A store writing to files in `dir` (created if missing), flushing its buffer when it
    /// passes `budget_bytes`. `config` should be a strategy config (`is_strategy`).
    pub fn new(config: &RegretConfig, dir: &Path, budget_bytes: usize) -> io::Result<DiskStrategyProvider> {
        assert!(config.is_strategy, "the disk store only keeps average strategies");
        fs::create_dir_all(dir)?;
        let header = needs_iteration(config);
        Ok(DiskStrategyProvider {
            inner: Arc::new(Inner {
                config: config.clone(),
                dir: dir.to_path_buf(),
                budget: budget_bytes,
                shards: (0..SECTIONS).map(|_| Padded(Mutex::new(Shard::new(header)))).collect(),
                state: RwLock::new(State::default()),
                next_file: AtomicU64::new(0),
                written: AtomicU64::new(0),
            }),
        })
    }
}

impl DiskStrategyProvider {
    /// Writes the buffer out now, and merges runs as `run` would
    pub fn flush_and_compact(&self) -> io::Result<()> {
        self.inner.flush()?;
        self.inner.compact()
    }
}

impl RegretProvider for DiskStrategyProvider {
    fn set_config(&mut self, config: &RegretConfig) {
        assert!(config.is_strategy, "the disk store only keeps average strategies");
        Arc::get_mut(&mut self.inner).expect("set_config after handing out handlers").config = config.clone();
    }

    fn get_handler(&mut self) -> Box<dyn RegretHandler> {
        Box::new(DiskStrategyHandler { inner: self.inner.clone() })
    }

    /// Flushes the buffer whenever it passes its budget, and merges runs; never returns
    fn run(&mut self) {
        let inner = &self.inner;
        loop {
            thread::sleep(Duration::from_millis(20));
            let buffered = inner.buffered_bytes();
            if buffered < inner.budget {
                continue;
            }
            let start = Instant::now();
            inner.flush().expect("Failed to write a strategy run");
            let flushed = start.elapsed();
            inner.compact().expect("Failed to merge strategy runs");
            eprintln!("(strategy store: flushed {:.2} GB of buffer in {:.1} s, merged in {:.1} s; {})",
                buffered as f64 / 1e9, flushed.as_secs_f64(), (start.elapsed() - flushed).as_secs_f64(), inner.describe());
        }
    }
}

pub struct DiskStrategyHandler {
    inner: Arc<Inner>,
}

impl RegretHandler for DiskStrategyHandler {
    fn get_regret(&self, player: Player, infoset_hash: u64, out: &mut Vec<f32>) -> Result<Lookup, Box<dyn error::Error>> {
        Ok(if self.inner.get(player, infoset_hash, out)? { Lookup::Found } else { Lookup::Unseen })
    }

    fn send_delta(&self, player: Player, infoset_hash: u64, regret_delta: &[f32], iteration: i32) -> Result<(), Box<dyn error::Error>> {
        //0 or 1 actions, nothing to do
        if regret_delta.len() < 2 {
            return Ok(());
        }
        let mut shard = self.inner.shards[shard_index(player, infoset_hash)].0.lock().unwrap();
        shard.apply(&self.inner.config, infoset_hash, regret_delta, iteration);
        Ok(())
    }

    /// The infosets in the RAM buffer only (the runs would need a merge to count)
    fn size(&self) -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regret::CompactRegretProvider;
    use crate::rng::FastRng;

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rust_mc_cfr-{}-{}", name, std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Flushing and merging along the way leaves the same sums as a store in memory
    #[test]
    fn matches_a_store_in_memory() {
        let mut config = RegretConfig::linear();
        config.is_strategy = true;
        let dir = test_dir("disk-strategy");
        let mut disk = DiskStrategyProvider::new(&config, &dir, usize::MAX).unwrap();
        let mut memory = CompactRegretProvider::<u64>::new(&config);
        let (d, m) = (disk.get_handler(), memory.get_handler());
        let mut rng = FastRng::from_seed(11);
        let mut flushes = 0;
        for iteration in 1..=30_000 {
            let key = rng.below(5000) as u64 * 0x9e37_79b9;
            let player = if rng.below(2) == 0 { Player::P1 } else { Player::P2 };
            let n = 2 + (key as usize >> 3) % 8;
            let delta: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
            d.send_delta(player, key, &delta, iteration).unwrap();
            m.send_delta(player, key, &delta, iteration).unwrap();
            if iteration % 1000 == 0 {
                disk.inner.flush().unwrap();
                disk.inner.compact().unwrap();
                flushes += 1;
            }
            if iteration % 7000 == 0 {
                check(&*d, &*m, &mut rng);
            }
        }
        assert_eq!(flushes, 30);
        // 30 flushes: merged down to fewer runs than that, spread over levels
        let runs = disk.inner.state.read().unwrap().runs.len();
        assert!(runs < 10, "{} runs", runs);
        check(&*d, &*m, &mut rng);
        // a final merge of everything still agrees
        let all = disk.inner.state.read().unwrap().runs.clone();
        disk.inner.merge(all, Some(9)).unwrap();
        assert_eq!(disk.inner.state.read().unwrap().runs.len(), 1);
        check(&*d, &*m, &mut rng);
        drop((d, disk));
        // the run files went away when closed
        let left = fs::read_dir(&dir).unwrap().count();
        let _ = fs::remove_dir(&dir);
        assert_eq!(left, 0, "run files left behind");
    }

    fn check(d: &dyn RegretHandler, m: &dyn RegretHandler, rng: &mut FastRng) {
        let (mut a, mut b) = (vec![], vec![]);
        for _ in 0..3000 {
            let key = rng.below(5200) as u64 * 0x9e37_79b9;
            for player in [Player::P1, Player::P2] {
                let found = d.get_regret(player, key, &mut a).unwrap();
                assert_eq!(found, m.get_regret(player, key, &mut b).unwrap());
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() <= 1e-5 * y.abs().max(1.0), "{:?} vs {:?}", a, b);
                }
            }
        }
    }
}
