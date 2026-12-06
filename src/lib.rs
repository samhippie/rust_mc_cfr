use rand::seq::SliceRandom;
use rand::Rng;
use std::thread;
use rand::distributions::Distribution;
use std::sync::{Barrier, Arc};
use std::sync::atomic::{AtomicU64, Ordering};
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

use game::Game;
use regret::RegretProvider;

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
  --algorithm A    cfr | linear | dcfr | plus (default cfr)
  --batch N        Traversals per player in one iteration, for the discounts and average
                   weights of linear, dcfr and plus (default 1: every traversal pair)
  --threads N      Worker threads (default: one per CPU, minus provider threads)
  --store S        shared: regrets in a lock-striped table every thread uses directly (default)
                   channel: regrets owned by provider threads, reached over channels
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
    shared_store: bool,
    print_strategy: bool,
    play_games: usize,
    play_human: bool,
    mcts_iterations: u64,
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
        shared_store: true,
        print_strategy: false,
        play_games: 0,
        play_human: false,
        mcts_iterations: 0,
    };

    fn number<T: std::str::FromStr>(flag: &str, value: Option<&String>) -> Result<T, String> {
        let value = value.ok_or(format!("{} needs a value", flag))?;
        value.replace('_', "").parse().map_err(|_| format!("Bad value for {}: {}", flag, value))
    }

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--iterations" => options.iterations = number(flag, args.next())?,
            "--eval-every" => options.eval_every = Some(number(flag, args.next())?),
            "--threads" => options.threads = Some(number(flag, args.next())?),
            "--shards" => options.shards = number(flag, args.next())?,
            "--batch" => options.batch = number(flag, args.next())?,
            "--play" => options.play_games = number(flag, args.next())?,
            "--mcts" => options.mcts_iterations = number(flag, args.next())?,
            "--strategy" => options.print_strategy = true,
            "--human" => options.play_human = true,
            "--store" => match args.next().map(|s| s.as_str()) {
                Some("shared") => options.shared_store = true,
                Some("channel") => options.shared_store = false,
                _ => return Err(String::from("--store must be shared or channel")),
            },
            "--algorithm" => {
                let name = args.next().ok_or("--algorithm needs a value")?;
                options.regret_config = regret::RegretConfig::from_name(name)
                    .ok_or(format!("Unknown algorithm: {}", name))?;
                options.algorithm = name.clone();
            }
            _ => return Err(format!("Unknown option: {}", flag)),
        }
    }
    if options.batch < 1 {
        return Err(String::from("--batch must be at least 1"));
    }
    if options.shards == 0 {
        return Err(String::from("--shards must be at least 1"));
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
    if options.shared_store {
        return vec![Box::new(regret::SharedRegretProvider::new(config))];
    }
    (0..options.shards).map(|_| {
        let mut provider = regret::HashRegretProvider::new();
        provider.set_config(config);
        Box::new(provider) as Box<dyn RegretProvider>
    }).collect()
}

/// Trains with MCCFR, reporting exploitability as it goes, and returns a strategy-only agent
///
/// `exact` says whether the game is small enough, with all its chance exposed, for exact best response.
pub fn train<G>(options: &Options, make_game: fn() -> G, exact: bool) -> cfr::CounterFactualRegret
    where G: Game + Clone + Send + 'static
{
    let provider_threads = if options.shared_store { 0 } else { 2 * options.shards };
    let cpus = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let num_threads = options.threads.unwrap_or_else(|| cpus.saturating_sub(provider_threads).max(1));
    let iterations = options.iterations;
    let eval_every = options.eval_every.unwrap_or_else(|| (iterations / 10).max(1)).max(1);
    let num_rounds = (iterations + eval_every - 1) / eval_every;

    println!("game {}, algorithm {} {:?}, batch {}", options.game, options.algorithm, options.regret_config, options.batch);
    println!("{} traversals on {} worker threads, {} store{}",
        iterations, num_threads, if options.shared_store { "shared" } else { "channel" },
        if options.shared_store { String::new() } else { format!(" with {} provider threads", provider_threads) });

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
        cfrs.push(cfr);
    }
    let strategy_handler = regret::RegretSharder::new(&mut strategy_providers);
    let strat_cfr = cfr::CounterFactualRegret::new_strat_only(Box::new(strategy_handler));

    // Channel providers run until the process exits; shared ones return at once
    for mut provider in regret_providers.into_iter().chain(strategy_providers.into_iter()) {
        thread::spawn(move || provider.run());
    }

    // Workers pull iteration numbers from a shared counter; every `eval_every` traversals
    // they all stop at the barrier while this thread measures the average strategy.
    let counter = Arc::new(AtomicU64::new(0));
    let barrier = Arc::new(Barrier::new(num_threads + 1));
    let mcts_providers: Arc<Vec<mcts_exploit::StrategyProvider>> = Arc::new(
        (0..8).map(|_| mcts_exploit::StrategyProvider::new()).collect()
    );
    let mcts_iterations = options.mcts_iterations / num_threads as u64;
    let children: Vec<thread::JoinHandle<Option<(f64, f64)>>> = cfrs.into_iter().map(|mut cfr| {
        let counter = counter.clone();
        let barrier = barrier.clone();
        let mcts_providers = mcts_providers.clone();
        thread::spawn(move || {
            for round in 0..num_rounds {
                let target = ((round + 1) * eval_every).min(iterations);
                loop {
                    let iteration = counter.fetch_add(1, Ordering::Relaxed);
                    if iteration >= target {
                        break;
                    }
                    cfr.set_iteration(iteration as i32);
                    cfr.search(make_game(), 0);
                }
                barrier.wait();
                barrier.wait();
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
        })
    }).collect();

    let mut strategy = |player: game::Player, infoset: &game::Infoset, n: usize| {
        strat_cfr.get_avg_strategy(player, infoset, n).expect("Strategy provider closed")
    };

    if exact {
        println!("iterations, seconds, br_value_p1, br_value_p2, nash_conv, exploitability, profile_value_p1");
    } else {
        println!("(no exact exploitability for this game; try --mcts)");
    }
    let mut training_time = Duration::from_secs(0);
    let mut round_start = Instant::now();
    for round in 0..num_rounds {
        barrier.wait();
        training_time += round_start.elapsed();
        let target = ((round + 1) * eval_every).min(iterations);
        counter.store(target, Ordering::Relaxed);
        if exact {
            let result = best_response::exploitability(&make_game(), &mut strategy);
            println!("{}, {:.2}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}",
                target, training_time.as_secs_f64(),
                result.best_response_values.0, result.best_response_values.1,
                result.nash_conv(), result.exploitability(), result.profile_value);
        } else {
            println!("iterations {}, seconds {:.2}", target, training_time.as_secs_f64());
        }
        round_start = Instant::now();
        barrier.wait();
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
    let mut rng = rand::thread_rng();
    let mut chance = rng::FastRng::new();

    loop {
        game.resolve_chance(&mut chance);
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

                let sampler = rand::distributions::WeightedIndex::new(&probs).unwrap();
                let action_index = sampler.sample(&mut rng);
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
    let mut rng = rand::thread_rng();
    let user_player = if rng.gen::<bool>() {
        game::Player::P1
    } else {
        game::Player::P2
    };
    println!("You are {}", user_player);
    let mut chance = rng::FastRng::new();

    loop {
        game.resolve_chance(&mut chance);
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
                        io::stdout().flush().ok().expect("Failed to flush stdout");
                        let mut action_index = String::new();
                        io::stdin().read_line(&mut action_index)
                            .expect("Failed to read line");

                        let action_index= action_index.trim().parse::<usize>();
                        if let Ok(i) = action_index {
                            if i < actions.len() {
                                break i;
                            }
                        }
                    };
                    let action = &actions[action_index];
                    println!("{} taking action {}", player, action);
                    game.take_turn(player, action);

                } else {
                    let infoset = game.get_infoset(player);
                    let probs = cfr.get_avg_strategy(player, &infoset, actions.len())
                        .expect("Failed to get strategy probabilities");

                    let sampler = rand::distributions::WeightedIndex::new(&probs).unwrap();
                    let action_index = sampler.sample(&mut rng);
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
                    -1.0 * reward
                };
                println!("User Reward: {}", reward);
                break;
            }
        }
    }
}


pub fn play_random_game<G: Game + Clone>(game: &mut G) {
    let mut rng = rand::thread_rng();
    let mut chance = rng::FastRng::new();

    loop {
        game.resolve_chance(&mut chance);
        println!("{}", game);
        match game.get_reward() {
            None => {
                let (player, actions) = game.get_turn();
                let action = actions.choose(&mut rng).expect("No actions in unfinished game");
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
