//! Topic 27: `lab probe`'s run, with the strategy it holds written out
//!
//!     t27_hold GAME RULE ESTIMATOR SEED WARM WINDOWS OUT
//!
//! Runs WARM sampled steps of RULE with ESTIMATOR (as `lab run --est` takes it), holds the
//! strategy the next step would play, and measures the regrets that the traversals after it
//! sample, as `runner::probe` does. WINDOWS are traversal counts, comma-separated, going up.
//!
//! With M action slots, numbered as in the tree, OUT.bin has little-endian f64s: the held
//! strategy[M], then per window its sum[M] and squares[M] (of each traversal's addition to
//! the slot, over the traversals so far). OUT.csv has one row per window:
//!     samples,traversals_p1,traversals_p2,nodes
//! nodes is the mean number of nodes per traversal. One thread, at idle priority.

use rust_mc_cfr::fp_mode;
use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::solver::{Algo, Rule, Solver};
use rust_mc_cfr::lab::tree::GameTree;
use std::fmt::Write as _;
use std::io::Write as _;

fn main() {
    lower_priority();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [game, rule, estimator, seed, warm, windows, out] = &args[..] else {
        eprintln!("t27_hold GAME RULE ESTIMATOR SEED WARM WINDOWS OUT");
        std::process::exit(2);
    };
    let tree: GameTree = games::build(game, 4).unwrap();
    let (estimator, chance, baseline) = Algo::parse_sampling(estimator).unwrap();
    let algo = Algo { baseline, chance, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 1) };
    let (seed, warm): (u64, u64) = (seed.parse().unwrap(), warm.parse().unwrap());
    let windows: Vec<u64> = windows.split(',').map(|w| w.parse().unwrap()).collect();
    assert!(windows.windows(2).all(|w| w[0] < w[1]), "windows go up");
    let (mut bytes, mut rows) = (vec![], String::from("samples,traversals_p1,traversals_p2,nodes\n"));
    std::thread::scope(|scope| {
        let work = || fp_mode::solving(|| {
            let mut solver = Solver::new(&tree, algo, seed);
            for _ in 0..warm {
                solver.step();
            }
            let mut sigma = vec![];
            solver.current_strategy(&mut sigma);
            put(&mut bytes, &sigma);
            solver.frozen = Some(sigma);
            solver.start_probe();
            let (touches, mut done) = (solver.touches, 0);
            for &window in &windows {
                while done < window {
                    solver.step();
                    done += 1;
                }
                let probe = solver.probe().unwrap();
                put(&mut bytes, &probe.sum);
                put(&mut bytes, &probe.squares);
                let nodes = (solver.touches - touches) as f64 / done as f64;
                writeln!(rows, "{},{},{},{}", done, probe.traversals[0], probe.traversals[1], nodes).unwrap();
            }
        });
        std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, work).unwrap();
    });
    std::fs::File::create(format!("{}.bin", out)).unwrap().write_all(&bytes).unwrap();
    std::fs::write(format!("{}.csv", out), rows).unwrap();
}

fn put(bytes: &mut Vec<u8>, values: &[f64]) {
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
}

#[cfg(windows)]
fn lower_priority() {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
    }
    const IDLE_PRIORITY_CLASS: u32 = 0x40;
    // Safety: both take and return plain values, and the pseudo-handle is always valid
    unsafe {
        SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS);
    }
}

#[cfg(not(windows))]
fn lower_priority() {}
