use std::thread;
use std::sync::{Barrier, Arc};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::io;
use std::io::prelude::*;

// Public so other crates can implement `game::Game` and train with `parse_args` and `train`.
pub mod game;
pub mod cfr;
pub mod regret;
pub mod rng;
mod mcts_exploit;
pub mod best_response;
pub mod fp_mode;
pub mod extrapolation;
pub mod full_width;
pub mod lab;

use game::Game;
use regret::{RegretHandler, RegretProvider};

const USAGE: &str = "\
Usage: rust_mc_cfr <game> [options]

Trains a strategy with external-sampling Monte Carlo CFR.

Games:
  kuhn           Kuhn poker (3 cards; P1's game value is -1/18)
  leduc          Leduc hold'em (6 cards, 2 rounds; P1's game value is about -0.0856)
  liars-dice     Liar's dice, one six-sided die each, sixes wild
  ocp            Gordon's One Card Poker (13 cards)
  rps            Rock paper scissors
  matrix         A 2x2 matrix game
  double-matrix  The 2x2 matrix game played twice
  tictactoe      Tic-tac-toe (perfect information)
  skulls         Skull, 1 skull and 2 flowers each (no exact exploitability: too big)

Options:
  --iterations N   Total traversals, alternating players (default 1000000)
  --eval-every N   Report exploitability every N traversals (default: iterations / 10)
  --eval-growth F  Space the reports geometrically instead: the first after --eval-every
                   traversals, each later one after F times as many as the one before
  --max-seconds S  Stop after S seconds of training (evaluations don't count), with a
                   last report then
  --max-infosets N Stop training once the regret table holds N infosets (with the shared
                   or compact store), with a last report then: a memory limit for big games, where
                   each infoset costs a few hundred bytes across the two tables
  --algorithm A    cfr | linear | dcfr | plus (default cfr); with --full-width also
                   pcfr+ | pdcfr+ (predictive regret matching)
  --sampling S     external: the updating player tries every action (default)
                   outcome: one sampled path per traversal (see --epsilon)
  --epsilon E      With --sampling outcome, how often the updating player explores
                   uniformly instead of following its strategy (default 0.6)
  --full-width     Full-width CFR instead of sampling: --iterations counts iterations,
                   each updating every infoset (one pass per player); needs the whole tree
                   in memory, so only for games with exact exploitability
  --restarts       With --full-width and plus, pcfr+ or pdcfr+: restart from the average or
                   an extrapolation of the latest iterates when one has half the
                   exploitability of the last restart. Each check costs about an iteration
                   and counts as one; the report is then of the best strategy the run has
  --predict-scale F  With pcfr+ or pdcfr+: multiply the prediction (the regrets the last
                   iteration added) by F, at least 0 (default 1). With --restarts, 0.25
                   did best on the lab's small games; on big ones it won or lost by
                   orders of magnitude depending on the game, so try both
  --switch S:F[:M] With --restarts and pcfr+ or pdcfr+: switch the whole run between the
                   prediction's scale and S whenever F times as many iterations as the run
                   had at its last restart or switch (at least M, default 100) pass without
                   a restart. 0.25:3 was the most even rule across the lab's games
  --gain M:C[:mass][:pooled]  With pcfr+ or pdcfr+: scale the prediction per infoset by
                   at most C/g - 1/2, where g is the infoset's gain in the lab's cycle model
                   (how fast its regrets fall per unit its strategy moves, a running mean
                   over M iterations, over its accumulated regret). 10:0.3 with --restarts
                   beat --switch 0.25:3 on every set of the lab's games it ran on. With
                   mass, where g > 2C after a pass the infoset's regrets are multiplied by
                   g/(2C) (a lift: no scale stops a cycle there). With pooled, k is one ratio
                   of running means over M passes rather than a mean of each pass's ratio
                   clipped at 0, and each infoset's pass after a restart is left out (the
                   lab's E18). With --restarts and --pace 0.1:undo, --gainp
                   10:0.6:mass:pooled had about 0.7 times the NashConv of --gainp 10:0.6 on
                   the lab's small games; mass without --pace did far worse
  --gainp M:C[:mass][:pooled]  --gain with k fitted to the regrets' change projected
                   through the strategy's normalisation (the lab's E16): the plain fit reads
                   a rare action's response as half of it, so --gain needs C far below 1
  --pace LO[:HI[:RATE]][:undo]  With --gain or --gainp: a step size per infoset from
                   the same gain g (the lab's /pace). Where 0 < g < LO the infoset
                   crawls, and its regrets are multiplied by g/LO, but by at least RATE
                   (default 0.5) a pass and never below the regrets the pass added; where
                   g > HI (0 or left out for none) they are multiplied by g/HI. With undo
                   (needs --restarts), a restart divides each infoset's regrets by the
                   product of the factors its pace applied since the last restart, taking
                   back what the pace did (the lab's E17). 0.1:undo with --restarts --gainp
                   10:0.6 was the lab's best rule on its big games and pokesim's endgames
  --pace-cap CAP[:FREE]  With --pace: the pace shrinks an infoset's regrets at most CAP
                   times all told, since the last restart with undo and else since the start
                   (CAP at least 1). Once restarts stop the pace can keep shrinking an
                   infoset that drifts, which keeps it drifting; in the lab's E18 a cap
                   of 100 ended that. With FREE (above 0), the cap holds only for shrinks
                   where g is FREE or more; below it the pace shrinks without limit, but
                   those shrinks still count towards the CAP (the lab's E19). 100 with
                   --restarts --gainp 10:0.6 --pace 0.1:undo is the recommended rule (the
                   lab's UC); until 2026-12-24 it was 100:0.001 (UCF), which did no better
  --warmup N       With --restarts: no restart checks before iteration N
  --trend          With --restarts: also restart along the iterate's drift, extrapolated
                   until an action's share reaches zero, when that does no worse than the
                   last restart (E12's trend restart): for plateaus where the iterate drifts
  --batch N        Traversals per player in one iteration, for the discounts and average
                   weights of linear, dcfr and plus (default 1: every traversal pair)
  --threads N      Worker threads (default: one per CPU, minus provider threads)
  --store S        shared: regrets in a lock-striped table every thread uses directly (default)
                   compact: the same, with values packed in big chunks: regrets as f32,
                   about half of shared's memory per infoset
                   channel: regrets owned by provider threads, reached over channels
  --strategy-dir D Keep the average strategy in files in directory D instead of RAM, with
                   a RAM buffer that's written out when full (deleted at exit)
  --strategy-buffer-mb N  That buffer's size (default 2048)
  --shards N       With --store channel, provider threads for regrets, and again for the
                   average strategy (default 2)
  --strategy       Print the average strategy for every infoset
  --play N         Print N self-play games
  --human          Play a game against the trained strategy
  --mcts N         Estimate exploitability with N iterations of MCTS best response
";

/// Training settings, from `parse_args`
pub struct Options {
    game: String,
    iterations: u64,
    eval_every: Option<u64>,
    regret_config: regret::RegretConfig,
    algorithm: String,
    batch: i32,
    threads: Option<usize>,
    shards: usize,
    store: Store,
    strategy_dir: Option<std::path::PathBuf>,
    strategy_buffer_mb: usize,
    print_strategy: bool,
    play_games: usize,
    play_human: bool,
    mcts_iterations: u64,
    eval_growth: Option<f64>,
    max_seconds: Option<f64>,
    full_width: bool,
    predict: bool,
    restarts: bool,
    predict_scale: Option<f64>,
    /// `--switch SCALE:F[:MIN]` and `--warmup N` (`FullWidth::with_switch`, `with_warmup`)
    switch: Option<(f64, f64, u64)>,
    warmup: Option<u64>,
    /// `--trend` (`FullWidth::with_trend`)
    trend: bool,
    /// `--gain MEMORY:MARGIN[:mass][:pooled]` (`FullWidth::with_gain`), or with `--gainp` the
    /// projected fit (`FullWidth::with_projected_gain`); with `mass`, `gain_lift`
    /// (`FullWidth::with_gain_lift`), and with `pooled`, `gain_pooled`
    /// (`FullWidth::with_pooled_gain`)
    gain: Option<(u32, f64)>,
    gain_projected: bool,
    gain_lift: bool,
    gain_pooled: bool,
    /// `--pace LO[:HI[:RATE]][:undo]` (`FullWidth::with_pace`), HI 0 for none; with `undo`,
    /// `pace_undo` (`FullWidth::with_pace_undone_at_restarts`)
    pace: Option<(f64, Option<f64>, f64)>,
    pace_undo: bool,
    /// `--pace-cap CAP[:FREE]` (`FullWidth::with_pace_cap`, and with FREE
    /// `FullWidth::with_pace_cap_free`)
    pace_cap: Option<f64>,
    pace_cap_free: Option<f64>,
    sampling: cfr::Sampling,
    max_infosets: Option<u64>,
}

impl Options {
    /// Whether `--full-width` was given (see `train_full_width`)
    pub fn full_width(&self) -> bool {
        self.full_width
    }
}

/// Where regrets (and, without --strategy-dir, the average strategy) are kept
#[derive(Clone, Copy, PartialEq, Debug)]
enum Store {
    Shared,
    Compact,
    Channel,
}

/// Parses `<game> [options]` as described in the usage text
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut args = args.iter();
    let game = args.next().ok_or("Missing game")?.clone();
    let mut options = Options {
        game,
        iterations: 1_000_000,
        eval_every: None,
        regret_config: regret::RegretConfig::vanilla(),
        algorithm: String::from("cfr"),
        batch: 1,
        threads: None,
        shards: 2,
        store: Store::Shared,
        strategy_dir: None,
        strategy_buffer_mb: 2048,
        print_strategy: false,
        play_games: 0,
        play_human: false,
        mcts_iterations: 0,
        eval_growth: None,
        max_seconds: None,
        full_width: false,
        predict: false,
        restarts: false,
        predict_scale: None,
        switch: None,
        warmup: None,
        trend: false,
        gain: None,
        gain_projected: false,
        gain_lift: false,
        gain_pooled: false,
        pace: None,
        pace_undo: false,
        pace_cap: None,
        pace_cap_free: None,
        sampling: cfr::Sampling::External,
        max_infosets: None,
    };
    let mut epsilon = 0.6f32;
    let mut outcome = false;

    fn number<T: std::str::FromStr>(flag: &str, value: Option<&String>) -> Result<T, String> {
        let value = value.ok_or(format!("{} needs a value", flag))?;
        value.replace('_', "").parse().map_err(|_| format!("Bad value for {}: {}", flag, value))
    }

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--iterations" => options.iterations = number(flag, args.next())?,
            "--eval-growth" => options.eval_growth = Some(number(flag, args.next())?),
            "--max-seconds" => options.max_seconds = Some(number(flag, args.next())?),
            "--max-infosets" => options.max_infosets = Some(number(flag, args.next())?),
            "--eval-every" => options.eval_every = Some(number(flag, args.next())?),
            "--threads" => options.threads = Some(number(flag, args.next())?),
            "--shards" => options.shards = number(flag, args.next())?,
            "--batch" => options.batch = number(flag, args.next())?,
            "--play" => options.play_games = number(flag, args.next())?,
            "--mcts" => options.mcts_iterations = number(flag, args.next())?,
            "--strategy" => options.print_strategy = true,
            "--human" => options.play_human = true,
            "--full-width" => options.full_width = true,
            "--restarts" => options.restarts = true,
            "--predict-scale" => options.predict_scale = Some(number(flag, args.next())?),
            "--warmup" => options.warmup = Some(number(flag, args.next())?),
            "--trend" => options.trend = true,
            "--gain" | "--gainp" => {
                let value = args.next().ok_or(format!("{} needs a value", flag))?;
                let bad = || format!("Bad value for {}: {} (MEMORY:MARGIN[:mass][:pooled])", flag, value);
                let parts: Vec<&str> = value.split(':').collect();
                if parts.len() < 2 {
                    return Err(bad());
                }
                if options.gain.is_some() {
                    return Err(String::from("--gain and --gainp are one option: give one"));
                }
                options.gain = Some((parts[0].parse().map_err(|_| bad())?, parts[1].parse().map_err(|_| bad())?));
                options.gain_projected = flag == "--gainp";
                // after the margin, the lift and the pooled fit, in either order, each once
                for part in &parts[2..] {
                    match *part {
                        "mass" if !options.gain_lift => options.gain_lift = true,
                        "pooled" if !options.gain_pooled => options.gain_pooled = true,
                        _ => return Err(bad()),
                    }
                }
            }
            "--pace" => {
                let value = args.next().ok_or(format!("{} needs a value", flag))?;
                let bad = || format!("Bad value for {}: {} (LO[:HI[:RATE]][:undo])", flag, value);
                let mut parts: Vec<&str> = value.split(':').collect();
                // a last field `undo`: restarts take back what the pace did
                options.pace_undo = parts.len() > 1 && parts.last() == Some(&"undo");
                if options.pace_undo {
                    parts.pop();
                }
                if parts.len() > 3 {
                    return Err(bad());
                }
                let low: f64 = parts[0].parse().map_err(|_| bad())?;
                let high: f64 = match parts.get(1) {
                    Some(h) => h.parse().map_err(|_| bad())?,
                    None => 0.0,
                };
                let rate: f64 = match parts.get(2) {
                    Some(r) => r.parse().map_err(|_| bad())?,
                    None => 0.5,
                };
                options.pace = Some((low, (high != 0.0).then_some(high), rate));
            }
            "--pace-cap" => {
                let value = args.next().ok_or(format!("{} needs a value", flag))?;
                let bad = || format!("Bad value for {}: {} (CAP[:FREE])", flag, value);
                let (cap, free) = match value.split_once(':') {
                    Some((cap, free)) => (cap, Some(free.replace('_', "").parse::<f64>().map_err(|_| bad())?)),
                    None => (value.as_str(), None),
                };
                options.pace_cap = Some(cap.replace('_', "").parse().map_err(|_| bad())?);
                options.pace_cap_free = free;
            }
            "--switch" => {
                let value = args.next().ok_or(format!("{} needs a value", flag))?;
                let parts: Vec<&str> = value.split(':').collect();
                let bad = || format!("Bad value for {}: {} (SCALE:F or SCALE:F:MIN)", flag, value);
                if !(2..=3).contains(&parts.len()) {
                    return Err(bad());
                }
                let scale: f64 = parts[0].parse().map_err(|_| bad())?;
                let factor: f64 = parts[1].parse().map_err(|_| bad())?;
                let least: u64 = if parts.len() == 3 { parts[2].parse().map_err(|_| bad())? } else { 100 };
                options.switch = Some((scale, factor, least));
            }
            "--epsilon" => epsilon = number(flag, args.next())?,
            "--sampling" => match args.next().map(|s| s.as_str()) {
                Some("external") => outcome = false,
                Some("outcome") => outcome = true,
                _ => return Err(String::from("--sampling must be external or outcome")),
            },
            "--store" => match args.next().map(|s| s.as_str()) {
                Some("shared") => options.store = Store::Shared,
                Some("compact") => options.store = Store::Compact,
                Some("channel") => options.store = Store::Channel,
                _ => return Err(String::from("--store must be shared, compact or channel")),
            },
            "--strategy-dir" => options.strategy_dir = Some(args.next().ok_or("--strategy-dir needs a value")?.into()),
            "--strategy-buffer-mb" => options.strategy_buffer_mb = number(flag, args.next())?,
            "--algorithm" => {
                let name = args.next().ok_or("--algorithm needs a value")?;
                (options.regret_config, options.predict) = match name.as_str() {
                    "pcfr+" => (regret::RegretConfig::predictive_plus(), true),
                    "pdcfr+" => (regret::RegretConfig::predictive_discounted_plus(), true),
                    _ => (regret::RegretConfig::from_name(name).ok_or(format!("Unknown algorithm: {}", name))?, false),
                };
                options.algorithm = name.clone();
            }
            _ => return Err(format!("Unknown option: {}", flag)),
        }
    }
    if !(0.0..=1.0).contains(&epsilon) || (outcome && epsilon == 0.0) {
        return Err(String::from("--epsilon must be in (0, 1]"));
    }
    if outcome {
        options.sampling = cfr::Sampling::Outcome { epsilon };
    }
    if options.batch < 1 {
        return Err(String::from("--batch must be at least 1"));
    }
    if options.eval_growth.is_some_and(|g| g.is_nan() || g <= 1.0) {
        return Err(String::from("--eval-growth must be more than 1"));
    }
    if options.shards == 0 {
        return Err(String::from("--shards must be at least 1"));
    }
    if options.predict && !options.full_width {
        return Err(format!("--algorithm {} needs --full-width", options.algorithm));
    }
    if options.restarts && !(options.full_width && options.regret_config.floor) {
        return Err(String::from("--restarts needs --full-width and a floored algorithm: plus, pcfr+ or pdcfr+"));
    }
    if let Some(scale) = options.predict_scale {
        if !options.predict {
            return Err(String::from("--predict-scale needs --algorithm pcfr+ or pdcfr+"));
        }
        if !(scale >= 0.0 && scale.is_finite()) {
            return Err(String::from("--predict-scale must be at least 0"));
        }
    }
    if let Some((scale, factor, least)) = options.switch {
        if !(options.predict && options.restarts) {
            return Err(String::from("--switch needs --restarts and --algorithm pcfr+ or pdcfr+"));
        }
        if !(scale >= 0.0 && scale.is_finite() && factor > 0.0 && factor.is_finite() && least >= 1) {
            return Err(String::from("--switch needs a scale of at least 0, a factor above 0 and a least count of at least 1"));
        }
    }
    if options.trend && !options.restarts {
        return Err(String::from("--trend needs --restarts"));
    }
    if let Some((memory, margin)) = options.gain {
        if !options.predict {
            return Err(String::from("--gain needs --algorithm pcfr+ or pdcfr+"));
        }
        if !(memory >= 1 && margin > 0.0 && margin <= 1.0) {
            return Err(String::from("--gain needs a memory of at least 1 and a margin in (0, 1]"));
        }
    }
    if let Some((low, high, rate)) = options.pace {
        if options.gain.is_none() {
            return Err(String::from("--pace needs --gain or --gainp: it is set from their gain"));
        }
        let bounds = low >= 0.0 && low.is_finite() && high.is_none_or(|h| h > low && h.is_finite()) && (low > 0.0 || high.is_some());
        if !(bounds && rate > 0.0 && rate < 1.0) {
            return Err(String::from("--pace needs LO at least 0, HI 0 (none) or above LO, RATE in (0, 1), and LO or HI above 0"));
        }
        if options.pace_undo && !options.restarts {
            return Err(String::from("--pace with undo needs --restarts: it is undone at restarts"));
        }
    }
    if let Some(cap) = options.pace_cap {
        if options.pace.is_none() {
            return Err(String::from("--pace-cap needs --pace: it caps what the pace shrinks"));
        }
        if !(cap >= 1.0 && cap.is_finite()) {
            return Err(String::from("--pace-cap must be at least 1"));
        }
        if options.pace_cap_free.is_some_and(|free| !(free > 0.0 && free.is_finite())) {
            return Err(String::from("--pace-cap's FREE must be above 0 and finite"));
        }
    }
    if let Some(n) = options.warmup {
        if !options.restarts {
            return Err(String::from("--warmup needs --restarts"));
        }
        if n == 0 {
            return Err(String::from("--warmup must be at least 1"));
        }
    }
    Ok(options)
}

pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print!("{}", USAGE);
        return;
    }
    let options = match parse_args(&args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{}\n\n{}", message, USAGE);
            std::process::exit(2);
        }
    };

    if options.full_width {
        match options.game.as_str() {
            "kuhn" => { train_full_width(&options, game::KuhnPoker::new, None); }
            "leduc" => { train_full_width(&options, game::Leduc::new, None); }
            "liars-dice" => { train_full_width(&options, game::LiarsDice::new, None); }
            "ocp" => { train_full_width(&options, game::OneCardPoker::new, None); }
            "rps" => { train_full_width(&options, game::MatrixGame::new_rock_paper_scissors, None); }
            other => {
                eprintln!("No full-width CFR for {} here

{}", other, USAGE);
                std::process::exit(2);
            }
        }
        return;
    }
    match options.game.as_str() {
        "kuhn" => { train(&options, game::KuhnPoker::new, true); }
        "leduc" => { train(&options, game::Leduc::new, true); }
        "liars-dice" => { train(&options, game::LiarsDice::new, true); }
        "ocp" => {
            let cfr = train(&options, game::OneCardPoker::new, true);
            if options.print_strategy {
                println!();
                println!("P(bet or call) when P2 is dealer, by card (Gordon's table layout):");
                print_ocp_table(&cfr);
            }
        }
        "rps" => { train(&options, game::MatrixGame::new_rock_paper_scissors, true); }
        "matrix" => { train(&options, || game::MatrixGame::new(2, vec![1.0, 0.9, -0.7, 1.0]), true); }
        "double-matrix" => { train(&options, || game::DoubleMatrixGame::new(2, vec![1.0, 0.9, -0.7, 1.0]), true); }
        "tictactoe" => { train(&options, game::TicTacToe::new, true); }
        "skulls" => { train(&options, || game::Skulls::manual_new(game::Player::P1, 1, 2), false); }
        other => {
            eprintln!("Unknown game: {}\n\n{}", other, USAGE);
            std::process::exit(2);
        }
    };
}

fn get_regret_providers(options: &Options, config: &regret::RegretConfig) -> Vec<Box<dyn RegretProvider>> {
    if config.is_strategy && let Some(dir) = &options.strategy_dir {
        let budget = options.strategy_buffer_mb << 20;
        let provider = regret::DiskStrategyProvider::new(config, dir, budget)
            .unwrap_or_else(|e| panic!("Couldn't use {} for the average strategy: {}", dir.display(), e));
        return vec![Box::new(provider)];
    }
    match options.store {
        Store::Shared => return vec![Box::new(regret::SharedRegretProvider::new(config))],
        // sums of many small additions want f64 (see regret::compact)
        Store::Compact if config.is_strategy => return vec![Box::new(regret::CompactRegretProvider::<u64>::new(config))],
        Store::Compact => return vec![Box::new(regret::CompactRegretProvider::<u32>::new(config))],
        Store::Channel => {}
    }
    (0..options.shards).map(|_| {
        let mut provider = regret::HashRegretProvider::new();
        provider.set_config(config);
        Box::new(provider) as Box<dyn RegretProvider>
    }).collect()
}

/// Extra columns for each report line: a header, and a function of the average strategy
/// (None for full-width CFR) and the traversals or iterations so far that returns the
/// matching values (comma-separated)
pub struct Report<'a> {
    pub header: String,
    pub columns: ReportColumns<'a>,
}

/// See `Report`
pub type ReportColumns<'a> = Box<dyn FnMut(Option<&cfr::CounterFactualRegret>, u64) -> String + 'a>;

/// Workers' stack size. A traversal recurses once per decision and chance event, and long
/// games (a full Pokémon battle) overflow the default 2 MB. This only reserves address
/// space; memory is committed as the stack grows.
const WORKER_STACK: usize = 256 << 20;

/// Ends the process if a worker panics, which would otherwise leave the others waiting at
/// the barrier forever
struct ExitOnPanic;

impl Drop for ExitOnPanic {
    fn drop(&mut self) {
        if thread::panicking() {
            eprintln!("A worker thread panicked; stopping");
            std::process::exit(101);
        }
    }
}

/// When to report: traversal counts, ending at `iterations`
fn report_points(iterations: u64, eval_every: u64, growth: Option<f64>) -> Vec<u64> {
    let mut points = vec![];
    let mut next = eval_every.max(1);
    while next < iterations {
        points.push(next);
        next = match growth {
            Some(g) => ((next as f64 * g).ceil() as u64).max(next + 1),
            None => next + eval_every.max(1),
        };
    }
    points.push(iterations);
    points
}

/// Trains with MCCFR, reporting exploitability as it goes, and returns a strategy-only agent
///
/// `exact` says whether the game is small enough, with all its chance exposed, for exact best response.
pub fn train<G>(options: &Options, make_game: fn() -> G, exact: bool) -> cfr::CounterFactualRegret
    where G: Game + Clone + Send + 'static
{
    train_with(options, make_game, exact, None)
}

/// `train`, with extra columns on every report line
pub fn train_with<G>(options: &Options, make_game: fn() -> G, exact: bool, mut report: Option<Report>) -> cfr::CounterFactualRegret
    where G: Game + Clone + Send + 'static
{
    let channel = options.store == Store::Channel;
    let provider_threads = if channel { 2 * options.shards } else { 0 };
    let cpus = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let num_threads = options.threads.unwrap_or_else(|| cpus.saturating_sub(provider_threads).max(1));
    let iterations = options.iterations;
    let eval_every = options.eval_every.unwrap_or_else(|| (iterations / 10).max(1)).max(1);
    let points = Arc::new(report_points(iterations, eval_every, options.eval_growth));

    println!("game {}, algorithm {} {:?}, batch {}, {:?} sampling", options.game, options.algorithm, options.regret_config, options.batch, options.sampling);
    println!("{} traversals on {} worker threads, {:?} store{}{}{}",
        iterations, num_threads, options.store,
        if channel { format!(" with {} provider threads", provider_threads) } else { String::new() },
        options.strategy_dir.as_ref().map(|d| format!(", average strategy in {} ({} MB buffer)", d.display(), options.strategy_buffer_mb)).unwrap_or_default(),
        options.max_seconds.map(|s| format!(", at most {} s", s)).unwrap_or_default());

    // Regrets and the average strategy each live in their own store.
    // With the channel store, provider threads own HashMaps and workers send them messages,
    // sharded by infoset hash; with the shared store, workers lock the table directly.
    let mut regret_config = options.regret_config.clone();
    let mut regret_providers = get_regret_providers(options, &regret_config);
    regret_config.is_strategy = true;
    let mut strategy_providers = get_regret_providers(options, &regret_config);

    let mut cfrs = vec![];
    for _ in 0..num_threads {
        let regret_handler = regret::RegretSharder::new(&mut regret_providers);
        let strategy_handler = regret::RegretSharder::new(&mut strategy_providers);
        let mut cfr = cfr::CounterFactualRegret::new(Box::new(regret_handler), Box::new(strategy_handler));
        cfr.set_batch(options.batch);
        cfr.set_sampling(options.sampling);
        cfrs.push(cfr);
    }
    let strategy_handler = regret::RegretSharder::new(&mut strategy_providers);
    let strat_cfr = cfr::CounterFactualRegret::new_strat_only(Box::new(strategy_handler));
    // for counting the infosets in the reports
    let regret_view = regret::RegretSharder::new(&mut regret_providers);

    // Channel providers run until the process exits; shared ones return at once
    for mut provider in regret_providers.into_iter().chain(strategy_providers) {
        thread::spawn(move || provider.run());
    }

    // Workers pull iteration numbers from a shared counter; at each report point they all
    // stop at the barrier while this thread measures the average strategy. `stop` ends
    // training early (the time limit), and `completed` counts the traversals done.
    let counter = Arc::new(AtomicU64::new(0));
    let completed = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(num_threads + 1));
    let mcts_providers: Arc<Vec<mcts_exploit::StrategyProvider>> = Arc::new(
        (0..8).map(|_| mcts_exploit::StrategyProvider::new()).collect()
    );
    let mcts_iterations = options.mcts_iterations / num_threads as u64;
    let children: Vec<thread::JoinHandle<Option<(f64, f64)>>> = cfrs.into_iter().map(|mut cfr| {
        let (counter, completed, stop, barrier) = (counter.clone(), completed.clone(), stop.clone(), barrier.clone());
        let points = points.clone();
        let mcts_providers = mcts_providers.clone();
        thread::Builder::new().stack_size(WORKER_STACK).spawn(move || {
            let _guard = ExitOnPanic;
            for &target in points.iter() {
                let mut done = 0;
                while !stop.load(Ordering::Relaxed) {
                    let iteration = counter.fetch_add(1, Ordering::Relaxed);
                    if iteration >= target {
                        break;
                    }
                    cfr.set_iteration(iteration);
                    cfr.search(make_game(), 0);
                    done += 1;
                }
                completed.fetch_add(done, Ordering::Relaxed);
                barrier.wait();
                barrier.wait();
                if stop.load(Ordering::Relaxed) {
                    break;
                }
            }
            let result = if mcts_iterations > 1 {
                let mut mcts = mcts_exploit::MonteCarloTreeSearch::new(Box::new(make_game), &cfr, mcts_providers);
                Some(mcts.run(mcts_iterations))
            } else {
                None
            };
            // Freeing a big game's millions of regret vectors can take longer than training did,
            // and the tables live until the process exits anyway
            std::mem::forget(cfr);
            result
        }).expect("Couldn't start a worker thread")
    }).collect();

    let mut strategy = |player: game::Player, infoset: &game::Infoset, n: usize| {
        strat_cfr.get_avg_strategy(player, infoset, n).expect("Strategy provider closed")
    };

    let extra_header = report.as_ref().map(|r| format!(", {}", r.header)).unwrap_or_default();
    if exact {
        println!("iterations, seconds, br_value_p1, br_value_p2, nash_conv, exploitability, profile_value_p1, eval_seconds, infosets{}", extra_header);
    } else {
        println!("(no exact exploitability for this game; try --mcts)");
        println!("iterations, seconds, eval_seconds, infosets{}", extra_header);
    }
    // the game tree for exact best responses, walked at the first report
    let mut evaluator = None;
    let limit = options.max_seconds.map(Duration::from_secs_f64);
    let mut training_time = Duration::from_secs(0);
    let mut round_start = Instant::now();
    for (round, &target) in points.iter().enumerate() {
        if limit.is_some() || options.max_infosets.is_some() {
            // wait for the workers to hand out every traversal up to the target, or for a limit
            let mut polls = 0u64;
            while counter.load(Ordering::Relaxed) < target {
                let out_of_time = limit.is_some_and(|l| training_time + round_start.elapsed() >= l);
                // counting locks every shard, so only every 100 ms
                polls += 1;
                let full = polls.is_multiple_of(50) && options.max_infosets
                    .is_some_and(|m| regret_view.size().is_some_and(|n| n as u64 >= m));
                if out_of_time || full {
                    if full {
                        println!("(stopping: the regret table reached --max-infosets)");
                    }
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                thread::sleep(Duration::from_millis(2));
            }
        }
        barrier.wait();
        training_time += round_start.elapsed();
        counter.store(target, Ordering::Relaxed);
        let done = completed.load(Ordering::Relaxed);
        let eval_start = Instant::now();
        let mut line = if exact {
            let evaluator = evaluator.get_or_insert_with(|| {
                let t = Instant::now();
                let e = best_response::ExactEvaluator::new(&make_game());
                println!("(exact evaluation: {} nodes, walked in {:.2} s)", e.nodes(), t.elapsed().as_secs_f64());
                e
            });
            let result = evaluator.exploitability(&mut strategy);
            format!("{}, {:.2}, {:.6}, {:.6}, {:.3e}, {:.3e}, {:.6}",
                done, training_time.as_secs_f64(),
                result.best_response_values.0, result.best_response_values.1,
                result.nash_conv(), result.exploitability(), result.profile_value)
        } else {
            format!("{}, {:.2}", done, training_time.as_secs_f64())
        };
        let extra = report.as_mut().map(|r| format!(", {}", (r.columns)(Some(&strat_cfr), done))).unwrap_or_default();
        let infosets = regret_view.size().map(|n| n.to_string()).unwrap_or_default();
        line += &format!(", {:.2}, {}{}", eval_start.elapsed().as_secs_f64(), infosets, extra);
        println!("{}", line);
        let last = stop.load(Ordering::Relaxed) || round + 1 == points.len();
        round_start = Instant::now();
        barrier.wait();
        if last {
            break;
        }
    }

    let mcts_results: Vec<(f64, f64)> = children.into_iter()
        .filter_map(|child| child.join().expect("Worker thread panicked"))
        .collect();
    if !mcts_results.is_empty() {
        let n = mcts_results.len() as f64;
        let p1 = mcts_results.iter().map(|r| r.0).sum::<f64>() / n;
        let p2 = mcts_results.iter().map(|r| r.1).sum::<f64>() / n;
        println!("MCTS best response estimate: p1 {:.4}, p2 {:.4}, exploitability {:.4}", p1, p2, (p1 + p2) / 2.0);
        println!("(MCTS can miss the best response, so this tends to underestimate)");
    }

    if options.print_strategy && options.game != "ocp" {
        println!();
        print_strategy(&make_game(), &strat_cfr);
    }

    for _ in 0..options.play_games {
        println!("---------------------------");
        play_cfr_game(&mut make_game(), &strat_cfr);
    }
    if options.play_human {
        play_user_game(&mut make_game(), &strat_cfr);
    }

    strat_cfr
}

/// Trains with full-width CFR (`full_width::FullWidth`), reporting exact exploitability
///
/// `--iterations`, `--eval-every` and `--eval-growth` count full iterations; `--algorithm`
/// picks the discounts, as for sampling. The tree walk before training isn't timed.
///
/// With `pcfr+`, `pdcfr+` or `--restarts` the report is of the best strategy the run has
/// (`FullWidth::best_exploitability`), and with `--restarts` the iterations include the
/// checks restarts make.
pub fn train_full_width<G>(options: &Options, make_game: fn() -> G, mut report: Option<Report>) -> full_width::FullWidth
    where G: Game + Clone + Send
{
    let iterations = options.iterations;
    let eval_every = options.eval_every.unwrap_or_else(|| (iterations / 10).max(1)).max(1);
    let points = report_points(iterations, eval_every, options.eval_growth);
    let scale = options.predict_scale.map(|s| format!(", prediction scaled by {}", s)).unwrap_or_default()
        + &options.switch.map(|(s, f, m)| format!(", switching to {} after {} times the last restart's iterations (at least {})", s, f, m)).unwrap_or_default()
        + &options.warmup.map(|n| format!(", no restart checks before iteration {}", n)).unwrap_or_default()
        + if options.trend { ", trend restarts" } else { "" }
        + &options.gain.map(|(m, c)| format!(", prediction held to {}/g - 1/2 by the cycle model's gain over {} iterations{}{}{}", c, m,
            if options.gain_projected { ", k projected" } else { "" },
            if options.gain_pooled { ", k pooled" } else { "" },
            if options.gain_lift { format!(", regrets lifted where g > {}", 2.0 * c) } else { String::new() })).unwrap_or_default()
        + &options.pace.map(|(low, high, rate)| {
            let shrink = if low > 0.0 { format!(", regrets shrunk where g < {} (by at least {} a pass)", low, rate) } else { String::new() };
            shrink + &high.map(|h| format!(", regrets lifted where g > {}", h)).unwrap_or_default()
        }).unwrap_or_default()
        + if options.pace_undo { ", the pace undone at restarts" } else { "" }
        + &options.pace_cap.map(|cap| format!(", the pace's shrinking capped at {} times", cap)).unwrap_or_default()
        + &options.pace_cap_free.map(|free| format!(" where g >= {}", free)).unwrap_or_default();
    println!("game {}, full-width CFR, algorithm {}{} {:?}", options.game, options.algorithm, scale, options.regret_config);
    let walk = Instant::now();
    let mut solver = full_width::FullWidth::new(&make_game(), options.regret_config.clone());
    if options.predict {
        solver = solver.predictive_scaled(options.predict_scale.unwrap_or(1.0));
    }
    if options.restarts {
        solver = solver.with_restarts(full_width::Restarts::default());
    }
    if let Some(n) = options.warmup {
        solver = solver.with_warmup(n);
    }
    if let Some((scale, factor, least)) = options.switch {
        solver = solver.with_switch(scale, factor, least);
    }
    if options.trend {
        solver = solver.with_trend();
    }
    if let Some((memory, margin)) = options.gain {
        solver = if options.gain_projected { solver.with_projected_gain(memory, margin) } else { solver.with_gain(memory, margin) };
    }
    if options.gain_lift {
        solver = solver.with_gain_lift();
    }
    if options.gain_pooled {
        solver = solver.with_pooled_gain();
    }
    if let Some((low, high, rate)) = options.pace {
        solver = solver.with_pace(low, high, rate);
    }
    if options.pace_undo {
        solver = solver.with_pace_undone_at_restarts();
    }
    if let Some(cap) = options.pace_cap {
        solver = solver.with_pace_cap(cap);
    }
    if let Some(free) = options.pace_cap_free {
        solver = solver.with_pace_cap_free(free);
    }
    let best = options.predict || options.restarts;
    println!("{} iterations{}; tree of {} nodes and {} infosets, walked in {:.2} s{}",
        iterations, options.max_seconds.map(|s| format!(", at most {} s", s)).unwrap_or_default(),
        solver.nodes(), solver.infosets(), walk.elapsed().as_secs_f64(),
        if best { "; reporting the best of the average, the last iterate and the last restart" } else { "" });
    let extra_header = report.as_ref().map(|r| format!(", {}", r.header)).unwrap_or_default();
    println!("iterations, seconds, br_value_p1, br_value_p2, nash_conv, exploitability, profile_value_p1, eval_seconds, infosets{}", extra_header);
    let limit = options.max_seconds.map(Duration::from_secs_f64);
    let mut training_time = Duration::from_secs(0);
    for &target in points.iter() {
        let start = Instant::now();
        let mut stop = false;
        while solver.work() < target {
            solver.iterate();
            if limit.is_some_and(|l| training_time + start.elapsed() >= l) {
                stop = true;
                break;
            }
        }
        training_time += start.elapsed();
        let eval_start = Instant::now();
        let result = if best { solver.best_exploitability() } else { solver.exploitability() };
        let extra = report.as_mut().map(|r| format!(", {}", (r.columns)(None, solver.iterations))).unwrap_or_default();
        println!("{}, {:.2}, {:.6}, {:.6}, {:.3e}, {:.3e}, {:.6}, {:.2}, {}{}",
            solver.work(), training_time.as_secs_f64(),
            result.best_response_values.0, result.best_response_values.1,
            result.nash_conv(), result.exploitability(), result.profile_value,
            eval_start.elapsed().as_secs_f64(), solver.infosets(), extra);
        if stop {
            break;
        }
    }
    if options.pace.is_some() {
        println!("pace: {} shrinks, {} lifts", solver.paced_down, solver.paced_up);
    }
    if options.gain_lift {
        println!("gain: {} lifts", solver.lifts);
    }
    solver
}

/// Prints the average strategy at every infoset
pub fn print_strategy<G: Game + Clone>(root: &G, cfr: &cfr::CounterFactualRegret) {
    let infosets = best_response::list_infosets(root);
    println!("Average strategy ({} infosets):", infosets.len());
    for info in infosets.iter() {
        let probs = cfr.get_avg_strategy(info.player, &info.infoset, info.actions.len())
            .expect("Strategy provider closed");
        let choices: Vec<String> = info.actions.iter().zip(probs.iter())
            .map(|(a, p)| format!("{} {:.3}", a, p))
            .collect();
        println!("{:<50} {}", info.label, choices.join("  "));
    }
}

//generate table like http://www.cs.cmu.edu/~ggordon/poker/
pub fn print_ocp_table(cfr : &cfr::CounterFactualRegret) {
    let num_cards = 13;

    print!("label,");
    for hand1 in 0..num_cards {
        print!("{},", hand1);
    }
    println!();

    print!("on pass,");
    for hand2 in 0..num_cards {
        let mut game = game::OneCardPoker::manual_new((0, hand2), game::Player::P2);
        game.take_turn(game::Player::P1, &game::OneCardPokerAction::Call);
        let probs = cfr.get_avg_strategy(game::Player::P2, &game.get_infoset(game::Player::P2), 2).unwrap();
        print!("{:.3},", probs[1]);
    }
    println!();

    print!("on bet,");
    for hand2 in 0..num_cards {
        let mut game = game::OneCardPoker::manual_new((0, hand2), game::Player::P2);
        game.take_turn(game::Player::P1, &game::OneCardPokerAction::Bet);
        let probs = cfr.get_avg_strategy(game::Player::P2, &game.get_infoset(game::Player::P2), 2).unwrap();
        print!("{:.3},", probs[1]);
    }
    println!();

    println!();

    print!("label,");
    for hand1 in 0..num_cards {
        print!("{},", hand1);
    }
    println!();

    print!("1st round,");
    for hand1 in 0..num_cards {
        let game = game::OneCardPoker::manual_new((hand1, 0), game::Player::P2);
        let probs = cfr.get_avg_strategy(game::Player::P1, &game.get_infoset(game::Player::P1), 2).unwrap();
        print!("{:.3},", probs[1]);
    }
    println!();
    print!("2nd round,");
    for hand1 in 0..num_cards {
        let mut game = game::OneCardPoker::manual_new((hand1, 0), game::Player::P2);
        game.take_turn(game::Player::P1, &game::OneCardPokerAction::Call);
        game.take_turn(game::Player::P2, &game::OneCardPokerAction::Bet);
        let probs = cfr.get_avg_strategy(game::Player::P1, &game.get_infoset(game::Player::P1), 2).unwrap();
        print!("{:.3},", probs[1]);
    }
    println!();

}

pub fn play_cfr_game<G: Game + Clone>(game: &mut G, cfr: &cfr::CounterFactualRegret) {
    let mut rng = rng::FastRng::new();

    loop {
        game.resolve_chance(&mut rng);
        println!();
        println!("{}", game);
        match game.get_reward() {
            None => {
                let (player, actions) = game.get_turn();
                let infoset = game.get_infoset(player);
                let probs = cfr.get_avg_strategy(player, &infoset, actions.len())
                    .expect("Failed to get strategy probabilities");

                println!("player {}", player);
                for (action, prob) in actions.iter().zip(probs.iter()) {
                    println!("action {}\tprob {}", action, prob);
                }

                let action_index = rng.sample_index(&probs);
                let action = &actions[action_index];

                println!("***Taking action {}", action);
                game.take_turn(player, action);
            },
            Some(reward) => {
                println!("Player 1 Reward: {}", reward);
                break;
            }
        }
    }
}

pub fn play_user_game<G: Game + Clone>(game: &mut G, cfr: &cfr::CounterFactualRegret) {
    let mut rng = rng::FastRng::new();
    let user_player = if rng.coin() {
        game::Player::P1
    } else {
        game::Player::P2
    };
    println!("You are {}", user_player);

    loop {
        game.resolve_chance(&mut rng);
        println!();
        match game.get_reward() {
            None => {
                let (player, actions) = game.get_turn();
                if player == user_player {
                    println!("{}", game.get_summary_string(player));
                    println!();
                    println!("User Player {}", player);

                    for (i, action) in actions.iter().enumerate() {
                        println!("action {}: {}", i, action);
                    }

                    let action_index = loop {
                        print!("Your action:");
                        io::stdout().flush().expect("Failed to flush stdout");
                        let mut action_index = String::new();
                        io::stdin().read_line(&mut action_index)
                            .expect("Failed to read line");

                        let action_index= action_index.trim().parse::<usize>();
                        if let Ok(i) = action_index
                            && i < actions.len() {
                                break i;
                            }
                    };
                    let action = &actions[action_index];
                    println!("{} taking action {}", player, action);
                    game.take_turn(player, action);

                } else {
                    let infoset = game.get_infoset(player);
                    let probs = cfr.get_avg_strategy(player, &infoset, actions.len())
                        .expect("Failed to get strategy probabilities");

                    let action_index = rng.sample_index(&probs);
                    let action = &actions[action_index];
                    println!("CFR Player {} takes action {}", player, action);

                    game.take_turn(player, action);
                }
            },
            Some(reward) => {
                println!("{}", game);
                let reward = if user_player == game::Player::P1 {
                    reward
                } else {
                    -reward
                };
                println!("User Reward: {}", reward);
                break;
            }
        }
    }
}


pub fn play_random_game<G: Game + Clone>(game: &mut G) {
    let mut rng = rng::FastRng::new();

    loop {
        game.resolve_chance(&mut rng);
        println!("{}", game);
        match game.get_reward() {
            None => {
                let (player, actions) = game.get_turn();
                let action = rng.choose(&actions).expect("No actions in unfinished game");
                println!("***Taking action {}", action);
                game.take_turn(player, action);
            },
            Some(reward) => {
                println!("Player 1 Reward: {}", reward);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Options, String> {
        let args: Vec<String> = line.split_whitespace().map(String::from).collect();
        parse_args(&args)
    }

    #[test]
    fn predict_scale_needs_a_predictive_algorithm() {
        let options = parse("leduc --full-width --predict-scale 0.25 --algorithm pdcfr+ --restarts").unwrap();
        assert_eq!(options.predict_scale, Some(0.25));
        assert_eq!(parse("leduc --full-width --algorithm pdcfr+").unwrap().predict_scale, None);
        assert!(parse("leduc --full-width --algorithm dcfr --predict-scale 0.5").is_err());
        assert!(parse("leduc --algorithm pcfr+ --predict-scale 0.5").is_err());
        assert!(parse("leduc --full-width --algorithm pcfr+ --predict-scale -1").is_err());
        assert!(parse("leduc --full-width --algorithm pcfr+ --predict-scale inf").is_err());
    }

    #[test]
    fn switch_and_warmup_need_restarts() {
        let options = parse("leduc --full-width --algorithm pdcfr+ --restarts --switch 0.25:3 --warmup 100").unwrap();
        assert_eq!((options.switch, options.warmup), (Some((0.25, 3.0, 100)), Some(100)));
        assert_eq!(parse("leduc --full-width --algorithm pdcfr+ --restarts --switch 0.25:3:1000").unwrap().switch, Some((0.25, 3.0, 1000)));
        assert!(parse("leduc --full-width --algorithm pdcfr+ --switch 0.25:3").is_err());
        assert!(parse("leduc --full-width --algorithm plus --restarts --switch 0.25:3").is_err());
        assert!(parse("leduc --full-width --algorithm pdcfr+ --restarts --switch 0.25").is_err());
        assert!(parse("leduc --full-width --algorithm pdcfr+ --restarts --switch 0.25:0").is_err());
        assert!(parse("leduc --full-width --algorithm pdcfr+ --warmup 100").is_err());
        assert!(parse("leduc --full-width --algorithm pdcfr+ --restarts --warmup 0").is_err());
        assert!(parse("leduc --full-width --algorithm pdcfr+ --restarts --trend").unwrap().trend);
        assert!(parse("leduc --full-width --algorithm pdcfr+ --trend").is_err());
        assert_eq!(parse("leduc --full-width --algorithm pdcfr+ --restarts --gain 10:0.3").unwrap().gain, Some((10, 0.3)));
        assert_eq!(parse("leduc --full-width --algorithm pcfr+ --gain 3:1").unwrap().gain, Some((3, 1.0)));
        let projected = parse("leduc --full-width --algorithm pdcfr+ --gainp 10:0.8").unwrap();
        assert_eq!((projected.gain, projected.gain_projected), (Some((10, 0.8)), true));
        assert!(parse("leduc --full-width --algorithm pdcfr+ --gain 10:0.3 --gainp 10:0.8").is_err());
        for bad in ["--algorithm plus --restarts --gain 10:0.3", "--algorithm pdcfr+ --gain 10", "--algorithm pdcfr+ --gain 0:0.3", "--algorithm pdcfr+ --gain 10:0", "--algorithm pdcfr+ --gain 10:1.5"] {
            assert!(parse(&format!("leduc --full-width {}", bad)).is_err(), "{}", bad);
        }
    }

    #[test]
    fn pace_needs_a_gain() {
        let pace = |line: &str| parse(&format!("leduc --full-width --algorithm pdcfr+ {}", line)).map(|o| o.pace);
        assert_eq!(pace("--gain 10:0.3 --pace 0.1").unwrap(), Some((0.1, None, 0.5)));
        assert_eq!(pace("--restarts --gainp 10:0.6 --pace 0.4:2").unwrap(), Some((0.4, Some(2.0), 0.5)));
        assert_eq!(pace("--gainp 10:0.6 --pace 0.4:0:0.8").unwrap(), Some((0.4, None, 0.8)));
        assert_eq!(pace("--gain 10:0.3 --pace 0.1:1:0.8").unwrap(), Some((0.1, Some(1.0), 0.8)));
        assert_eq!(pace("--pace 0:2 --gain 10:0.3").unwrap(), Some((0.0, Some(2.0), 0.5)));
        assert_eq!(pace("--gain 10:0.3").unwrap(), None);
        // without a gain there is no g to set the pace from
        assert!(pace("--pace 0.4").is_err());
        assert!(pace("--restarts --pace 0.4:2").is_err());
        for bad in ["0", "0:0", "0:0:0.8", "-0.1", "0.4:0.4", "0.4:0.2", "0.4:-1", "0.4:2:0", "0.4:2:1", "0.4:2:1.5", "0.4:2:0.5:1", "x", "0.4:", "inf"] {
            assert!(pace(&format!("--gain 10:0.3 --pace {}", bad)).is_err(), "{}", bad);
        }
    }

    /// `undo` as the pace's last field: it reads after any of the pace's forms, and is
    /// refused without restarts, which it acts at
    #[test]
    fn pace_undo_needs_restarts() {
        let pace = |line: &str| parse(&format!("leduc --full-width --algorithm pdcfr+ --gainp 10:0.6 {}", line)).map(|o| (o.pace, o.pace_undo));
        assert_eq!(pace("--restarts --pace 0.1:undo").unwrap(), (Some((0.1, None, 0.5)), true));
        assert_eq!(pace("--restarts --pace 0.4:2:undo").unwrap(), (Some((0.4, Some(2.0), 0.5)), true));
        assert_eq!(pace("--pace 0.4:0:0.8:undo --restarts").unwrap(), (Some((0.4, None, 0.8)), true));
        assert_eq!(pace("--restarts --pace 0:2:0.8:undo").unwrap(), (Some((0.0, Some(2.0), 0.8)), true));
        // without it, as before
        assert_eq!(pace("--restarts --pace 0.4:2:0.8").unwrap(), (Some((0.4, Some(2.0), 0.8)), false));
        assert_eq!(pace("--pace 0.1").unwrap(), (Some((0.1, None, 0.5)), false));
        assert_eq!(pace("--restarts").unwrap(), (None, false));
        // the last --pace is the one that counts, undo and all
        assert_eq!(pace("--restarts --pace 0.1:undo --pace 0.2").unwrap(), (Some((0.2, None, 0.5)), false));
        // the undo acts at restarts: without them it is refused, with its own message
        for line in ["--pace 0.1:undo", "--pace 0.4:2:0.8:undo"] {
            let message = pace(line).unwrap_err();
            assert!(message.contains("undo") && message.contains("--restarts"), "{}: {}", line, message);
        }
        // and it still needs the gain
        assert!(parse("leduc --full-width --algorithm pdcfr+ --restarts --pace 0.1:undo").is_err());
        for bad in ["undo", "0.1:undo:0.5", "0.1:undo:undo", "0.4:2:0.5:1:undo", "0.1:UNDO", "0.1:undo:", "0:undo", "0:0:undo", "0.4:0.2:undo", "0.4:2:1:undo"] {
            assert!(pace(&format!("--restarts --pace {}", bad)).is_err(), "{}", bad);
        }
    }

    /// `mass` (the lift) and `pooled` (the pooled fit) after the gain's margin: on --gain and
    /// --gainp alike, in either order, each at most once; anything else there is refused with
    /// the form in the message
    #[test]
    fn gain_takes_mass_and_pooled() {
        let gain = |line: &str| parse(&format!("leduc --full-width --algorithm pdcfr+ {}", line)).map(|o| (o.gain, o.gain_projected, o.gain_lift, o.gain_pooled));
        assert_eq!(gain("--gainp 10:0.6:mass:pooled").unwrap(), (Some((10, 0.6)), true, true, true));
        assert_eq!(gain("--gainp 10:0.6:pooled:mass").unwrap(), (Some((10, 0.6)), true, true, true));
        assert_eq!(gain("--gain 10:0.3:mass").unwrap(), (Some((10, 0.3)), false, true, false));
        assert_eq!(gain("--gain 3:1:pooled").unwrap(), (Some((3, 1.0)), false, false, true));
        assert_eq!(gain("--gainp 10:0.8").unwrap(), (Some((10, 0.8)), true, false, false));
        assert_eq!(gain("--restarts").unwrap(), (None, false, false, false));
        // E18's rule, whole
        assert!(gain("--restarts --gainp 10:0.6:mass:pooled --pace 0.1:undo").is_ok());
        for bad in ["10:0.6:mass:mass", "10:0.6:pooled:pooled", "10:0.6:mass:pooled:mass", "10:0.6:pool", "10:0.6:MASS", "10:0.6:undo", "10:0.6:", "10:0.6:mass:", "10:mass", "10:pooled:0.6", "mass:pooled", "10::mass"] {
            for flag in ["--gain", "--gainp"] {
                let message = gain(&format!("{} {}", flag, bad)).unwrap_err();
                assert!(message.contains("(MEMORY:MARGIN[:mass][:pooled])"), "{} {}: {}", flag, bad, message);
            }
        }
        // still one gain, for prediction, with its memory and margin checked
        assert!(gain("--gain 10:0.3:mass --gainp 10:0.6:pooled").is_err());
        assert!(parse("leduc --full-width --algorithm plus --restarts --gainp 10:0.6:mass:pooled").is_err());
        assert!(gain("--gainp 0:0.6:mass").is_err());
        assert!(gain("--gainp 10:1.5:pooled").is_err());
    }

    /// `--pace-cap CAP`: with any pace, the undo and restarts or not, in any place on the
    /// line; refused without a pace, with its own message, and below 1 or not finite
    #[test]
    fn pace_cap_needs_a_pace() {
        let cap = |line: &str| parse(&format!("leduc --full-width --algorithm pdcfr+ --gainp 10:0.6 {}", line)).map(|o| (o.pace, o.pace_undo, o.pace_cap));
        // E18's UC, whole
        assert_eq!(cap("--restarts --pace 0.1:undo --pace-cap 100").unwrap(), (Some((0.1, None, 0.5)), true, Some(100.0)));
        assert_eq!(cap("--pace-cap 4 --restarts --pace 0.4").unwrap(), (Some((0.4, None, 0.5)), false, Some(4.0)));
        assert_eq!(cap("--pace 0.1:2 --pace-cap 1").unwrap(), (Some((0.1, Some(2.0), 0.5)), false, Some(1.0)));
        assert_eq!(cap("--pace 0.1 --pace-cap 2.5").unwrap().2, Some(2.5));
        assert_eq!(cap("--restarts --pace 0.1:undo").unwrap().2, None);
        // the cap bounds what the pace shrinks: without one it is refused, with its own message
        for line in ["--pace-cap 100", "--restarts --pace-cap 100"] {
            let message = cap(line).unwrap_err();
            assert!(message.contains("--pace-cap needs --pace"), "{}: {}", line, message);
        }
        for bad in ["0.5", "0", "-1", "inf", "NaN", "x", "100:undo"] {
            assert!(cap(&format!("--restarts --pace 0.1:undo --pace-cap {}", bad)).is_err(), "{}", bad);
        }
        assert!(cap("--pace 0.1 --pace-cap").is_err());
        // and the pace still needs its gain
        assert!(parse("leduc --full-width --algorithm pdcfr+ --restarts --pace 0.1:undo --pace-cap 100").is_err());
    }

    /// `--pace-cap CAP:FREE`: FREE read with the cap, and refused at 0 or below, not
    /// finite, not a number or empty, with a third field, or with a bad CAP
    #[test]
    fn pace_cap_free() {
        let cap = |line: &str| parse(&format!("leduc --full-width --algorithm pdcfr+ --gainp 10:0.6 {}", line)).map(|o| (o.pace_undo, o.pace_cap, o.pace_cap_free));
        // E19's UCF, whole
        assert_eq!(cap("--restarts --pace 0.1:undo --pace-cap 100:0.001").unwrap(), (true, Some(100.0), Some(0.001)));
        assert_eq!(cap("--pace-cap 4:1e-300 --pace 0.4").unwrap(), (false, Some(4.0), Some(1e-300)));
        assert_eq!(cap("--pace 0.4 --pace-cap 4").unwrap(), (false, Some(4.0), None));
        for bad in ["100:0", "100:-1", "100:-0.001", "100:x", "100:inf", "100:NaN", "100:", "100:0.001:1", "100:undo", "0.5:0.001", ":0.001", "x:0.001"] {
            let line = format!("--restarts --pace 0.1:undo --pace-cap {}", bad);
            assert!(cap(&line).is_err(), "{}", bad);
        }
        assert!(cap("--pace-cap 100:0.001").unwrap_err().contains("--pace-cap needs --pace"));
        assert!(cap("--pace 0.1 --pace-cap 100:0").unwrap_err().contains("FREE"));
    }
}
