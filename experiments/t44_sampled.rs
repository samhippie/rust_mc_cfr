//! Topic 44, P10: the lab's recommended sampled rule on the chain games, for players with little memory
//!
//! `rustc -O experiments/t44_sampled.rs` (standard library only); driven by `t44_sampled.py`.
//!
//!     t44_sampled run LEAVES STAGES SEEDS WORK,WORK,... TRAINING...      a CSV row per training, seed and work
//!     t44_sampled policy LEAVES STAGES SEED WORK TRAINING OUT            one run's average policy, as f64s
//!     t44_sampled score LEAVES STAGES POLICY                             the two gains against a policy in that form
//!     t44_sampled probe LEAVES STAGES SEED TRAVERSALS TRAINING POLICY OUT  mean regrets and average weights a
//!                                                                        traversal adds while POLICY is played
//! and for part 4, where some of the training is against opponents who remember everything (t44_part4.py):
//!     t44_sampled shares LEAVES STAGES SEEDS WORK,WORK,... MEMORY:SHARE...   a CSV row per arm, seed and work
//!     t44_sampled apart LEAVES STAGES SEED STEPS,STEPS,... MEMORY        share 100, each pairing scored after STEPS of its own
//!     t44_sampled mixed LEAVES STAGES SEED CYCLES MEMORY:SHARE POLICIES OUT  `probe` for the two with little memory
//! and for the follow-up F3 (t44_follow.py), `shares` with SHARE late+new or 25+new, and
//!     t44_sampled average LEAVES STAGES SEED WORK MEMORY:SHARE OUT       S1's and S2's average policy after WORK, as f64s
//!
//! A training is `MEMORY,MEMORY`: what player 1 and player 2 remember (all, counts, last2). LEAVES holds
//! player 1's payoffs as f64s, [end history][player 1's type][player 2's].
//!
//! THE RULE is `dcfr:2:0.5:1` with `os:0.6+even:all/predict` and the clock `1000/hold:10`, as `Solver::walk`
//! in src/lab/solver.rs does it, down to the order of the arithmetic. So with full memory on both sides a run
//! gives the lab's NashConv to 1e-16 (`t44_sampled.py gate`).
//!   * A traversal samples one path. Its player explores with probability 0.6, the other plays its strategy.
//!   * Every draw (the deal, the other's actions, its own) takes the next point of a golden ratio sequence that
//!     belongs to the tree node and the traversing player.
//!   * Players alternate after 10 traversals, whose regrets are added together at the end of the ten. A batch
//!     of 1,000 traversals a player is one iteration t: regrets owe t^2 / (t^2 + 1) if positive and
//!     t^0.5 / (t^0.5 + 1) if negative for each iteration passed, and strategies enter the average with weight t.
//!
//! WHAT MEMORY CHANGES. Regrets, average and strategy belong to (player, stage, own type, memory state), and all
//! histories of a state share them. A path meets a state at most once, since the stage is part of it.
//!   * The regrets of a state are the sum of its histories' counterfactual regrets.
//!   * The average needs no choice either: each visit adds the strategy with (chance's and the player's own
//!     reach) over the probability of being sampled, so a state's histories weigh in by the player's own reach,
//!     as in ways A and B of t44_memory.py.
//!   * The baseline stays with the tree's edges and is shared by nothing. It is only a control variate, so it
//!     may know more than the players do. During a hold no strategy moves, so "the value under the strategy
//!     after the update" is the value just sampled, as in the lab.
//!
//! SHARES. S1 and S2 have little memory, F1 and F2 remember everything. There are three pairings: C = (S1, S2),
//! X1 = (S1, F2), X2 = (F1, S2). A pairing-step is one hold of player 1's traversals and then one of player 2's.
//! Share 0 repeats C, 25 repeats C C C X1 X2, 100 repeats X1 X2, and `late` is 0 until the first pairing-step at
//! or past a work of 1,000 and then 25.
//!   * `late+new` is `late`, and `25+new` is 25, with one thing more: at that moment (between two pairing-steps, the
//!     first time a work of 1,000 is reached) S1's and S2's averages are set to nothing. Regrets, discounts, the clock
//!     and the weight t go on. With @WORK behind the share the moment comes at that work instead, @never not at all.
//!     A mark that the last traversal before the moment reaches is still scored with the old average.
//!   * A player's regrets, average and discounts are one table, whichever pairing it plays in. Baselines and draws
//!     belong to the pairing, and each pairing's draws start as a training of its own with that seed would.
//!   * One clock: an iteration is 1,000 traversals of S1 and of S2, in all pairings together. F1 and F2 use it too,
//!     and `late` starts them from nothing at its current t. In `run` both players' traversals count, as in the lab.
//!   * S1's average grows whenever the other player traverses, S2 or F2. What a visit adds weighs in expectation
//!     chance's reach times S1's own, whoever traverses, so the two sources go in alike.
//!
//! WORK is nodes visited over the tree's nodes. The lab counts the deal, both players' decisions and the end:
//! 2 stages + 2 a traversal. A checkpoint is the first traversal at or past its target.

use std::collections::HashMap;
use std::io::Write;

const EPSILON: f64 = 0.6;
const BATCH: u64 = 1000;
const HOLD: u64 = 10;
/// Of the discounts on positive and on negative regrets
const EXPONENTS: [f64; 2] = [2.0, 0.5];
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

// ---------------------------------------------------------------- the game and the memories

struct Game {
    stages: usize,
    /// Player 1's payoffs, [end history * 4 + 2 * player 1's type + player 2's]
    leaves: Vec<f64>,
    /// Nodes of the tree below player 1's decision with so many stages to go
    size: Vec<usize>,
}

impl Game {
    fn new(path: &str, stages: usize) -> Game {
        let leaves = floats(path);
        assert_eq!(leaves.len(), 4usize.pow(stages as u32 + 1));
        let mut size = vec![1];
        for k in 0..stages {
            size.push(1 + 2 * (1 + 2 * size[k]));
        }
        Game { stages, leaves, size }
    }

    fn nodes(&self) -> usize {
        1 + 4 * self.size[self.stages]
    }
}

/// For every stage k: the memory state of each of the 4^k histories (base 4, digit 2a + b, the last stage lowest)
fn states(memory: &str, stages: usize) -> Vec<Vec<u32>> {
    (0..stages)
        .map(|k| {
            let mut seen = HashMap::new();
            (0..4usize.pow(k as u32))
                .map(|h| {
                    let key = match memory {
                        "all" => h,
                        "last2" => h % 16,
                        // how often each pair came up, 4 bits each
                        "counts" => (0..k).map(|i| 1 << (4 * (h >> (2 * i) & 3))).sum(),
                        _ => panic!("no such memory: {memory}"),
                    };
                    let next = seen.len() as u32;
                    *seen.entry(key).or_insert(next)
                })
                .collect()
        })
        .collect()
}

fn floats(path: &str) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}

fn save(path: &str, x: &[f64]) {
    std::fs::write(path, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

// ---------------------------------------------------------------- the solver

/// What is kept for a player's type in a memory state (one cache line)
#[derive(Clone, Default)]
#[repr(align(64))]
struct Entry {
    regrets: [f64; 2],
    /// This hold's regrets so far
    held: [f64; 2],
    sums: [f64; 2],
    /// The iteration the regrets are discounted up to
    last: u32,
    marked: bool,
}

/// A decision node of the tree: where its draws stand on either player's traversals, and its edges' baselines
#[derive(Clone, Default)]
struct Node {
    points: [u64; 2],
    baseline: [f64; 2],
}

/// What one player learns, with whomever it is paired
struct Table {
    /// [stage][history] -> state
    map: Vec<Vec<u32>>,
    /// [stage] -> the first of its entries (state * 2 + type)
    first: Vec<usize>,
    entries: Vec<Entry>,
    held: Vec<usize>,
    /// Whether its traversals move the clock
    clock: bool,
    /// For `probe` and `mixed`: this strategy is played, by entry, and nothing is discounted
    frozen: Option<Vec<[f64; 2]>>,
}

/// Two players' traversals against each other
struct Pairing {
    /// Player 1's table and player 2's
    tables: [usize; 2],
    /// Stage k's start at (4^(k+1) - 4), then (history * 4 + types) * 3: player 1's node, player 2's after 0 and 1
    nodes: Vec<Node>,
    root_points: [u64; 2],
    root_baseline: [f64; 4],
    steps: u64,
}

struct Solver<'g> {
    game: &'g Game,
    tables: Vec<Table>,
    pairings: Vec<Pairing>,
    touches: u64,
    /// Traversals so far that move the clock
    clock: u64,
    /// ln of the products of the discount factors up to each iteration, positive and negative
    logs: [Vec<f64>; 2],
}

fn number(point: u64) -> f64 {
    (point >> 11) as f64 / (1u64 << 53) as f64
}

/// The index whose slice of the cumulative probabilities holds `x`; rounding past the end gives the last that can be
fn pick<const N: usize>(mut x: f64, probs: [f64; N]) -> usize {
    let mut last = N - 1;
    for (i, p) in probs.into_iter().enumerate() {
        if p > 0.0 {
            if x < p {
                return i;
            }
            x -= p;
            last = i;
        }
    }
    last
}

fn matched(r: [f64; 2]) -> [f64; 2] {
    let r = r.map(|x| x.max(0.0));
    let total = r[0] + r[1];
    if total > 0.0 { [r[0] / total, r[1] / total] } else { [0.5; 2] }
}

fn node_at(stage: usize, h: usize, types: usize) -> usize {
    (4usize.pow(stage as u32 + 1) - 4) + (h * 4 + types) * 3
}

impl Table {
    fn new(memory: &str, stages: usize, clock: bool) -> Table {
        let map = states(memory, stages);
        let (mut first, mut at) = (vec![], 0);
        for stage in &map {
            first.push(at);
            at += 2 * (*stage.iter().max().unwrap() as usize + 1);
        }
        Table { map, first, entries: vec![Entry::default(); at], held: vec![], clock, frozen: None }
    }

    fn entry(&self, stage: usize, h: usize, kind: usize) -> usize {
        self.first[stage] + self.map[stage][h] as usize * 2 + kind
    }

    /// Per entry: the average policy (uniform where nothing was added), or the last one
    fn policy(&self, average: bool) -> Vec<[f64; 2]> {
        self.entries.iter().map(|e| matched(if average { e.sums } else { e.regrets })).collect()
    }

    /// An entry's numbers for every [stage][history][own type]
    fn spread(&self, x: &[[f64; 2]]) -> Vec<f64> {
        let mut out = vec![];
        for (k, map) in self.map.iter().enumerate() {
            for h in 0..map.len() {
                for kind in 0..2 {
                    out.extend(x[self.entry(k, h, kind)]);
                }
            }
        }
        out
    }

    /// `spread` the other way round, to be played from now on
    fn freeze(&mut self, x: &[f64]) {
        let mut frozen = vec![[0.5; 2]; self.entries.len()];
        for (k, map) in self.map.iter().enumerate() {
            for h in 0..map.len() {
                for kind in 0..2 {
                    let i = wide(k, h, kind);
                    frozen[self.entry(k, h, kind)] = [x[i], x[i + 1]];
                }
            }
        }
        self.frozen = Some(frozen);
    }
}

/// Where [stage][history][type] stands in a player's policy written out for every history
fn wide(stage: usize, h: usize, kind: usize) -> usize {
    (((4usize.pow(stage as u32) - 1) / 3 + h) * 2 + kind) * 2
}

impl Pairing {
    fn new(tables: [usize; 2], stages: usize, seed: u64) -> Pairing {
        let nodes = vec![Node::default(); 4usize.pow(stages as u32 + 1) - 4];
        // every sequence starts at a random point; the lab's generator (src/rng.rs) and its order: the deal for
        // both players, then the decisions in the tree's order, player 1's traversals first
        let mut rng = Rng::new(seed ^ 0x6576_656e_6472_6177);
        let mut pairing = Pairing { tables, nodes, root_points: [rng.next(), rng.next()], root_baseline: [0.0; 4], steps: 0 };
        for player in 0..2 {
            for types in 0..4 {
                pairing.start_points(&mut rng, player, stages, 0, 0, types);
            }
        }
        pairing
    }

    fn start_points(&mut self, rng: &mut Rng, player: usize, stages: usize, stage: usize, h: usize, types: usize) {
        if stage == stages {
            return;
        }
        let at = node_at(stage, h, types);
        self.nodes[at].points[player] = rng.next();
        for a in 0..2 {
            self.nodes[at + 1 + a].points[player] = rng.next();
            for b in 0..2 {
                self.start_points(rng, player, stages, stage + 1, h * 4 + 2 * a + b, types);
            }
        }
    }

    fn draw(&mut self, node: usize, player: usize) -> f64 {
        let point = &mut self.nodes[node].points[player];
        let x = number(*point);
        *point = point.wrapping_add(GOLDEN);
        x
    }
}

impl<'g> Solver<'g> {
    /// One training of two players
    fn new(game: &'g Game, memory: [&str; 2], seed: u64, most_steps: u64) -> Solver<'g> {
        let n = game.stages;
        Solver::with(game, memory.map(|m| Table::new(m, n, true)).into(), vec![Pairing::new([0, 1], n, seed)], most_steps)
    }

    /// S1, S2, F1, F2 and the pairings C, X1, X2
    fn mixed(game: &'g Game, memory: &str, seed: u64, most_steps: u64) -> Solver<'g> {
        let n = game.stages;
        let tables = [(memory, true), (memory, true), ("all", false), ("all", false)].map(|(m, clock)| Table::new(m, n, clock));
        Solver::with(game, tables.into(), [[0, 1], [0, 3], [2, 1]].map(|t| Pairing::new(t, n, seed)).into(), most_steps)
    }

    fn with(game: &'g Game, tables: Vec<Table>, pairings: Vec<Pairing>, most_steps: u64) -> Solver<'g> {
        // the lab's table for its closed form (src/regret/discount.rs)
        let logs = EXPONENTS.map(|e| {
            let mut sum = 0.0;
            let mut out = vec![sum];
            for t in 1..=most_steps / (2 * BATCH) + 2 {
                sum -= (t as f64).powf(-e).ln_1p();
                out.push(sum);
            }
            out
        });
        Solver { game, tables, pairings, touches: 0, clock: 0, logs }
    }

    /// The factor that regrets discounted up to iteration `from` owe at `to`
    fn discount(&self, which: usize, from: u64, to: u64) -> f64 {
        if to == from + 1 {
            let w = (from as f64).powf(EXPONENTS[which]);
            return w / (w + 1.0);
        }
        (self.logs[which][to as usize - 1] - self.logs[which][from as usize - 1]).exp()
    }

    /// The strategy an entry plays at iteration `t`, its regrets brought up to date
    fn strategy(&mut self, table: usize, i: usize, t: u64) -> [f64; 2] {
        if let Some(frozen) = &self.tables[table].frozen {
            return frozen[i];
        }
        let last = self.tables[table].entries[i].last as u64;
        if last < t {
            if last > 0 {
                let owed = [self.discount(0, last, t), self.discount(1, last, t)];
                for r in &mut self.tables[table].entries[i].regrets {
                    *r *= if *r > 0.0 { owed[0] } else { owed[1] };
                }
            }
            self.tables[table].entries[i].last = t as u32;
        }
        matched(self.tables[table].entries[i].regrets)
    }

    /// The next traversal of a pairing
    fn step(&mut self, c: usize) {
        let n = self.game.stages;
        let tables = self.pairings[c].tables;
        let player = (self.pairings[c].steps / HOLD % 2) as usize;
        let t = self.clock / (2 * BATCH) + 1;
        let weight = if self.tables[tables[0]].frozen.is_some() { 1.0 } else { t as f64 };
        let point = &mut self.pairings[c].root_points[player];
        let deal = pick(number(*point), [0.25; 4]);
        *point = point.wrapping_add(GOLDEN);
        let kinds = [deal >> 1, deal & 1];
        // the way down: per decision its node, entry, strategy, action, and for the player's own also the ratio of
        // the others' probability of getting here to the sampling's, and the sampling's of the action
        let mut path = [(0usize, 0usize, [0.0f64; 2], 0usize, 0.0f64, 0.0f64); 32];
        let (mut h, mut ratio) = (0, 1.0);
        for k in 0..n {
            let mut pair = [0; 2];
            for p in 0..2 {
                let node = node_at(k, h, deal) + if p == 1 { 1 + pair[0] } else { 0 };
                let entry = self.tables[tables[p]].entry(k, h, kinds[p]);
                let s = self.strategy(tables[p], entry, t);
                let x = self.pairings[c].draw(node, player);
                if p == player {
                    let a = pick(x, s.map(|s| EPSILON / 2.0 + (1.0 - EPSILON) * s));
                    let q = EPSILON / 2.0 + (1.0 - EPSILON) * s[a];
                    path[2 * k + p] = (node, entry, s, a, ratio, q);
                    ratio /= q;
                    pair[p] = a;
                } else {
                    for (sum, s) in self.tables[tables[p]].entries[entry].sums.iter_mut().zip(s) {
                        *sum += weight * ratio * s;
                    }
                    let a = pick(x, s);
                    path[2 * k + p] = (node, entry, s, a, 0.0, 0.0);
                    pair[p] = a;
                }
            }
            h = h * 4 + 2 * pair[0] + pair[1];
        }
        // the way up: values are player 1's
        let mut v = self.game.leaves[h * 4 + deal];
        let sign = if player == 0 { 1.0 } else { -1.0 };
        let (learner, pairing) = (&mut self.tables[tables[player]], &mut self.pairings[c]);
        for i in (0..2 * n).rev() {
            let (node, entry, s, a, ratio, q) = path[i];
            let baseline = &mut pairing.nodes[node].baseline;
            let b = *baseline;
            baseline[a] = v;
            if i % 2 == player {
                let mut now = b;
                now[a] = b[a] + (v - b[a]) / q;
                v = s[0] * now[0] + s[1] * now[1];
                let e = &mut learner.entries[entry];
                for x in 0..2 {
                    e.held[x] += ratio * sign * (now[x] - v);
                }
                if !e.marked {
                    e.marked = true;
                    learner.held.push(entry);
                }
            } else {
                v = s[0] * b[0] + s[1] * b[1] + v - b[a];
            }
        }
        pairing.root_baseline[deal] = v;
        self.touches += 2 * n as u64 + 2;
        self.clock += learner.clock as u64;
        pairing.steps += 1;
        if pairing.steps % HOLD == 0 {
            while let Some(i) = learner.held.pop() {
                let e = &mut learner.entries[i];
                e.marked = false;
                for x in 0..2 {
                    e.regrets[x] += std::mem::take(&mut e.held[x]);
                }
            }
        }
    }

    /// What an opponent who remembers everything gets against player `p`'s average or last policy in this table
    fn gain(&self, table: usize, p: usize, average: bool) -> f64 {
        let (table, x) = (&self.tables[table], self.tables[table].policy(average));
        gain(self.game, p, |k, h, kind| x[table.entry(k, h, kind)])
    }

    /// ",average1,average2,last1,last2" of a pair of tables
    fn gains(&self, tables: [usize; 2]) -> String {
        [true, false].iter().flat_map(|&average| [0, 1].map(|p| format!(",{:?}", self.gain(tables[p], p, average)))).collect()
    }
}

/// Which pairing plays next, a pairing-step at a time
struct Schedule {
    order: &'static [usize],
    at: usize,
    /// For `late`: the nodes visited at which the order changes to share 25
    change: Option<u64>,
    /// For `+new`: the nodes visited at which the averages of S1 and S2 start again, and the order from there on
    renew: Option<(u64, &'static [usize])>,
}

const QUARTER: &[usize] = &[0, 0, 0, 1, 2];

impl Schedule {
    fn new(share: &str, change: u64) -> Schedule {
        let (order, change, renew): (&[usize], _, _) = match share {
            "0" => (&[0], None, None),
            "25" => (QUARTER, None, None),
            "100" => (&[1, 2], None, None),
            "late" => (&[0], Some(change), None),
            "25+new" => (QUARTER, None, Some((change, QUARTER))),
            "late+new" => (&[0], None, Some((change, QUARTER))),
            _ => panic!("no such share: {share}"),
        };
        Schedule { order, at: 0, change, renew }
    }

    /// `+new`, before the first pairing-step that begins at or past its moment. `25+new` keeps its place in the order
    fn renew(&mut self, solver: &mut Solver) {
        if let Some((moment, order)) = self.renew
            && solver.touches >= moment
            && solver.pairings[self.order[self.at]].steps % (2 * HOLD) == 0
        {
            for table in &mut solver.tables[..2] {
                for e in &mut table.entries {
                    e.sums = [0.0; 2];
                }
            }
            if self.order != order {
                (self.order, self.at) = (order, 0);
            }
            self.renew = None;
        }
    }

    /// One traversal
    fn step(&mut self, solver: &mut Solver) {
        self.renew(solver);
        let c = self.order[self.at];
        solver.step(c);
        if solver.pairings[c].steps % (2 * HOLD) == 0 {
            self.at = (self.at + 1) % self.order.len();
            if self.change.is_some_and(|change| solver.touches >= change) {
                *self = Schedule { order: QUARTER, at: 0, change: None, renew: None };
            }
        }
    }
}

/// What an opponent who remembers everything gets against player `p`'s policy; `at(stage, history, type)`
fn gain(game: &Game, p: usize, at: impl Fn(usize, usize, usize) -> [f64; 2]) -> f64 {
    let n = game.stages;
    // the player's own reach [history * 2 + type], stage by stage
    let mut reach = vec![1.0; 2];
    for k in 0..n {
        let mut next = vec![0.0; reach.len() * 4];
        for h in 0..reach.len() / 2 {
            for kind in 0..2 {
                let s = at(k, h, kind);
                for c in 0..4 {
                    next[(h * 4 + c) * 2 + kind] = reach[h * 2 + kind] * s[if p == 0 { c >> 1 } else { c & 1 }];
                }
            }
        }
        reach = next;
    }
    // the other's values [history * 2 + the other's type], the player's reach and the deal's 1/4 included
    let mut v = vec![0.0; reach.len()];
    for h in 0..reach.len() / 2 {
        for other in 0..2 {
            for kind in 0..2 {
                let u = if p == 0 { -game.leaves[h * 4 + 2 * kind + other] } else { game.leaves[h * 4 + 2 * other + kind] };
                v[h * 2 + other] += 0.25 * reach[h * 2 + kind] * u;
            }
        }
    }
    while v.len() > 2 {
        v = (0..v.len() / 4)
            .map(|i| {
                let (h, other) = (i / 2, i % 2);
                let get = |c: usize| v[(h * 4 + c) * 2 + other];
                // the pair is 2a + b, and the player's own action is summed out
                if p == 0 { (get(0) + get(2)).max(get(1) + get(3)) } else { (get(0) + get(1)).max(get(2) + get(3)) }
            })
            .collect();
    }
    v[0] + v[1]
}

/// The lab's generator (xoshiro256++, seeded by splitmix64)
struct Rng([u64; 4]);

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut x = seed;
        Rng([0; 4].map(|_: u64| {
            x = x.wrapping_add(GOLDEN);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }))
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.0;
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
}

// ---------------------------------------------------------------- the command line

/// The first two tables' regrets a traversal of their own, then what their averages got a traversal of the other's
fn means(solver: &Solver, own: [f64; 2], others: [f64; 2]) -> Vec<f64> {
    let mean = |p: usize, f: fn(&Entry) -> [f64; 2], count: f64| {
        let table = &solver.tables[p];
        table.spread(&table.entries.iter().map(|e| f(e).map(|v| v / count)).collect::<Vec<_>>())
    };
    let mut out: Vec<f64> = (0..2).flat_map(|p| mean(p, |e| e.regrets, own[p])).collect();
    out.extend((0..2).flat_map(|p| mean(p, |e| e.sums, others[p])));
    out
}

/// On a thread of its own, as the lab solves: on Windows the main thread's `exp` and `powf` round differently
/// (src/fp_mode.rs)
fn main() {
    std::thread::Builder::new().stack_size(1 << 26).spawn(command).unwrap().join().unwrap();
}

fn command() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args[i].as_str();
    let game = Game::new(arg(1), arg(2).parse().unwrap());
    let nodes = game.nodes() as f64;
    let target = |work: &str| (work.parse::<f64>().unwrap() * nodes).ceil() as u64;
    let pair = |training: &'static str| -> [&'static str; 2] { training.split(',').collect::<Vec<_>>().try_into().unwrap() };
    let kept = |i: usize| -> &'static str { args[i].clone().leak() };
    let a_step = 2 * game.stages as u64 + 2;
    // MEMORY:SHARE or MEMORY:SHARE@WORK, the work at which `late` and `+new` change
    let arm = |i: usize| {
        let (memory, share) = arg(i).split_once(':').unwrap();
        let (share, at) = share.split_once('@').unwrap_or((share, "1000"));
        (memory, share, Schedule::new(share, if at == "never" { u64::MAX } else { target(at) }))
    };
    match arg(0) {
        "run" => {
            let mut out = std::io::stdout().lock();
            writeln!(out, "first,second,seed,target,steps,touches,average1,average2,last1,last2").unwrap();
            let works: Vec<&str> = arg(4).split(',').collect();
            for i in 5..args.len() {
                let memory = pair(kept(i));
                for seed in arg(3).split(',') {
                    let mut solver = Solver::new(&game, memory, seed.parse().unwrap(), target(works[works.len() - 1]) / a_step + 1);
                    for work in &works {
                        while solver.touches < target(work) {
                            solver.step(0);
                        }
                        writeln!(out, "{},{},{seed},{work},{},{}{}", memory[0], memory[1], solver.pairings[0].steps, solver.touches, solver.gains([0, 1])).unwrap();
                    }
                }
            }
        }
        "policy" => {
            let most = target(arg(4));
            let mut solver = Solver::new(&game, pair(kept(5)), arg(3).parse().unwrap(), most / a_step + 1);
            while solver.touches < most {
                solver.step(0);
            }
            save(arg(6), &solver.tables.iter().flat_map(|t| t.spread(&t.policy(true))).collect::<Vec<_>>());
        }
        "score" => {
            let x = floats(arg(3));
            let half = x.len() / 2;
            let g = [0, 1].map(|p| gain(&game, p, |k, h, kind| {
                let i = p * half + wide(k, h, kind);
                [x[i], x[i + 1]]
            }));
            println!("{:?},{:?}", g[0], g[1]);
        }
        "probe" => {
            let most: u64 = arg(4).parse().unwrap();
            let mut solver = Solver::new(&game, pair(kept(5)), arg(3).parse().unwrap(), 1);
            let x = floats(arg(6));
            let half = x.len() / 2;
            for (table, x) in solver.tables.iter_mut().zip(x.chunks(half)) {
                table.freeze(x);
            }
            while solver.pairings[0].steps < most {
                solver.step(0);
            }
            // each player learns on half of the traversals
            save(arg(7), &means(&solver, [most as f64 / 2.0; 2], [most as f64 / 2.0; 2]));
        }
        "shares" => {
            let mut out = std::io::stdout().lock();
            writeln!(out, "memory,share,seed,target,steps_c,steps_x1,steps_x2,touches,average1,average2,last1,last2").unwrap();
            let works: Vec<&str> = arg(4).split(',').collect();
            for i in 5..args.len() {
                for seed in arg(3).split(',') {
                    let (memory, share, mut schedule) = arm(i);
                    let mut solver = Solver::mixed(&game, memory, seed.parse().unwrap(), target(works[works.len() - 1]) / a_step + 1);
                    for work in &works {
                        while solver.touches < target(work) {
                            schedule.step(&mut solver);
                        }
                        let steps = [0, 1, 2].map(|c| solver.pairings[c].steps.to_string()).join(",");
                        writeln!(out, "{memory},{share},{seed},{work},{steps},{}{}", solver.touches, solver.gains([0, 1])).unwrap();
                    }
                }
            }
        }
        "apart" => {
            println!("first,second,seed,steps,average1,average2,last1,last2");
            let marks: Vec<u64> = arg(4).split(',').map(|x| x.parse().unwrap()).collect();
            let mut solver = Solver::mixed(&game, arg(5), arg(3).parse().unwrap(), 2 * marks[marks.len() - 1]);
            let mut schedule = Schedule::new("100", 0);
            while solver.pairings[2].steps < marks[marks.len() - 1] {
                let c = schedule.order[schedule.at];
                schedule.step(&mut solver);
                if marks.contains(&solver.pairings[c].steps) {
                    let names = if c == 1 { [arg(5), "all"] } else { ["all", arg(5)] };
                    println!("{},{},{},{}{}", names[0], names[1], arg(3), solver.pairings[c].steps, solver.gains(solver.pairings[c].tables));
                }
            }
        }
        "mixed" => {
            let (memory, share) = arg(5).split_once(':').unwrap();
            let mut solver = Solver::mixed(&game, memory, arg(3).parse().unwrap(), 1);
            let x = floats(arg(6));
            for (table, x) in solver.tables.iter_mut().zip(x.chunks(x.len() / 4)) {
                table.freeze(x);
            }
            let mut schedule = Schedule::new(share, 0);
            for _ in 0..arg(4).parse::<u64>().unwrap() * schedule.order.len() as u64 * 2 * HOLD {
                schedule.step(&mut solver);
            }
            // S1 learns in C and X1, S2 in C and X2; each one's average grows while the other side traverses, as often
            let [c, x1, x2] = [0, 1, 2].map(|c| solver.pairings[c].steps as f64 / 2.0);
            save(arg(7), &means(&solver, [c + x1, c + x2], [c + x1, c + x2]));
        }
        "average" => {
            let (memory, _, mut schedule) = arm(5);
            let most = target(arg(4));
            let mut solver = Solver::mixed(&game, memory, arg(3).parse().unwrap(), most / a_step + 1);
            while solver.touches < most {
                schedule.step(&mut solver);
            }
            save(arg(6), &solver.tables[..2].iter().flat_map(|t| t.spread(&t.policy(true))).collect::<Vec<_>>());
        }
        what => panic!("no such command: {what}"),
    }
}
