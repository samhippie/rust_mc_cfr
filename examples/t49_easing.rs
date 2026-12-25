//! Topic 49: easing off the pull, the uniform share or the step at the end of training, in tables.
//! The update is that of t29_rungs.rs (`hold`, `turns`), copied; new are the share, the schedules and the branches.
//!
//!     t49_easing run    GAME STEP PULL SHARE BATCH SEED BRANCHES [dump=DIR] [trace=INFOSET:PASS,PASS,...]
//!     t49_easing plain  GAME STEP PULL SHARE EVERY BATCH SEED MARKS [trace=...]
//!     t49_easing second GAME STEP PULL SHARE BATCH RNG POLICY
//!
//! At each infoset, new policy ~ (policy * reference^(STEP a) * e^(STEP q))^(1 / (1 + STEP a)), a = the pull, q = the actions' values given
//! that the infoset was reached (payoffs times 2 / range). The reference is the stored copy of the policy, mixed with a SHARE of uniform
//! play anew in every pass, so a falling share acts at once. BATCH 0 takes exact values; K the mean over K external-sampling traversals a
//! player and pass, and leaves alone infosets that weren't visited. The average has weight 0.99 a pass on the past, of reach-weighted plans.
//!
//! `run`: a trunk of 800 passes from uniform play, copying every 100. Then every branch (of keep, pull, share, pull+share, pull+step), each
//! from the trunk's average, which is also the copy, and with the same random state:
//!   first part, 200 passes: what is eased falls from its base value in pass 1 to its end value in pass 200, pull and step (to a fifth) in a
//!   straight line, the share (to 0.5%) by a constant factor; a copy after pass 100;
//!   second part, 100 passes at the end values, again from the branch's own average, which is also the copy. Both parts start the average anew.
//! Prints what,branch,pass,policy,value:
//!   trunk    NashConv over the payoff range after 800 passes, of the average (`avg`) and of the `last` policy
//!   first    the same after a branch's first part
//!   second   the same after 20, 40, 60, 80, 100 passes of the second part
//!   gap      branch keep only: the difference between the two actions' values (times 2 / range) when both play the final average, the mean
//!            over infosets weighted by how often they are reached; `pass` is the stage (a player's how-manieth decision), 0 all stages
//! dump=DIR writes the policies as f64 and the random state after them as u64, little-endian: trunk, first-BRANCH, second-BRANCH.
//! trace=I:P prints to stderr what the update used at infoset I in passes P of every part.
//!
//! `plain`: the trunk alone with a copy every EVERY passes, printing pass,policy,value at MARKS. With SHARE 0 it is t29_rungs.
//! `second`: the second part alone, from a dumped policy and random state (RNG, a number), with constant STEP, PULL and SHARE.

use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::tree::{Evaluator, GameTree, Kind};

const TRUNK: u64 = 800;
const EVERY: u64 = 100;
const FALL: u64 = 200;
const HOLD: u64 = 100;
const READINGS: [u64; 5] = [20, 40, 60, 80, 100];
const LAST_SHARE: f64 = 0.005;

#[derive(Clone, Copy)]
struct Settings {
    step: f64,
    pull: f64,
    share: f64,
}

impl Settings {
    /// Where a branch ends
    fn eased(self, branch: &str) -> Settings {
        let (mut pull, mut share, mut step) = (false, false, false);
        match branch {
            "keep" => {}
            "pull" => pull = true,
            "share" => share = true,
            "pull+share" => (pull, share) = (true, true),
            "pull+step" => (pull, step) = (true, true),
            _ => panic!("no branch {branch}"),
        }
        Settings {
            step: if step { self.step / 5.0 } else { self.step },
            pull: if pull { self.pull / 5.0 } else { self.pull },
            share: if share { LAST_SHARE } else { self.share },
        }
    }

    /// Pass T of the first part: these settings in pass 1, `end` in pass FALL
    fn falling(self, end: Settings, t: u64) -> Settings {
        if t == FALL {
            return end;
        }
        let f = (t - 1) as f64 / (FALL - 1) as f64;
        Settings {
            step: self.step + (end.step - self.step) * f,
            pull: self.pull + (end.pull - self.pull) * f,
            share: if end.share == self.share { self.share } else { self.share * (end.share / self.share).powf(f) },
        }
    }
}

struct Learner<'g> {
    g: &'g GameTree,
    scale: f64,
    logits: Vec<f64>,
    /// The stored copy, and the share that `reference` has mixed into it (None: out of date)
    copy: Vec<f64>,
    mixed: Option<f64>,
    reference: Vec<f64>,
    sigma: Vec<f64>,
    /// Per action, its values summed with the weights that `weight` sums per infoset
    q: Vec<f64>,
    weight: Vec<f64>,
    reach: Vec<f64>,
    value: Vec<f64>,
    rng: u64,
}

impl Learner<'_> {
    fn random(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn payoff(&self, node: usize, player: u8) -> f64 {
        let v = self.g.nodes[node].value * self.scale;
        if player == 0 { v } else { -v }
    }

    /// `player`'s exact action values, weighted by chance's and the opponent's reach
    fn exact(&mut self, player: u8) {
        let g = self.g;
        self.reach[0] = 1.0;
        for (i, n) in g.nodes.iter().enumerate() {
            let slot = if let Kind::Decision(_) = n.kind { g.actions(n.infoset as usize).start } else { 0 };
            for (k, e) in g.edges(i).enumerate() {
                let p = match n.kind {
                    Kind::Chance => g.chance[e],
                    Kind::Decision(who) if who != player => self.sigma[slot + k],
                    _ => 1.0,
                };
                self.reach[g.children[e] as usize] = self.reach[i] * p;
            }
        }
        for (i, n) in g.nodes.iter().enumerate().rev() {
            self.value[i] = match n.kind {
                Kind::Terminal => self.payoff(i, player),
                Kind::Chance => g.edges(i).map(|e| g.chance[e] * self.value[g.children[e] as usize]).sum(),
                Kind::Decision(who) => {
                    let slot = g.actions(n.infoset as usize).start;
                    let mut v = 0.0;
                    for (k, e) in g.edges(i).enumerate() {
                        let x = self.value[g.children[e] as usize];
                        v += self.sigma[slot + k] * x;
                        if who == player {
                            self.q[slot + k] += self.reach[i] * x;
                        }
                    }
                    if who == player {
                        self.weight[n.infoset as usize] += self.reach[i];
                    }
                    v
                }
            };
        }
    }

    /// One external-sampling traversal for `player`, each visit with weight 1
    fn sample(&mut self, node: usize, player: u8) -> f64 {
        let g = self.g;
        let n = g.nodes[node];
        match n.kind {
            Kind::Terminal => self.payoff(node, player),
            Kind::Decision(who) if who == player => {
                let slot = g.actions(n.infoset as usize).start;
                let mut v = 0.0;
                for (k, e) in g.edges(node).enumerate() {
                    let x = self.sample(g.children[e] as usize, player);
                    self.q[slot + k] += x;
                    v += self.sigma[slot + k] * x;
                }
                self.weight[n.infoset as usize] += 1.0;
                v
            }
            kind => {
                let mut x = self.random();
                let slot = if kind == Kind::Chance { 0 } else { g.actions(n.infoset as usize).start };
                let mut child = 0;
                for (k, e) in g.edges(node).enumerate() {
                    let p = if kind == Kind::Chance { g.chance[e] } else { self.sigma[slot + k] };
                    if p > 0.0 {
                        child = g.children[e] as usize;
                        if x < p {
                            break;
                        }
                        x -= p;
                    }
                }
                self.sample(child, player)
            }
        }
    }

    /// Makes `reference` the stored copy with a share of uniform play
    fn mix(&mut self, share: f64) {
        if self.mixed == Some(share) {
            return;
        }
        self.mixed = Some(share);
        if share == 0.0 {
            self.reference.copy_from_slice(&self.copy);
            return;
        }
        for i in 0..self.g.infosets() {
            let range = self.g.actions(i);
            let uniform = 1.0 / range.len() as f64;
            for s in range {
                self.reference[s] = ((1.0 - share) * self.copy[s].exp() + share * uniform).ln();
            }
        }
    }

    /// Steps at `player`'s infosets, leaving `sigma` as it was
    fn step(&mut self, player: u8, eta: f64, alpha: f64) {
        for i in 0..self.g.infosets() {
            if self.g.info_player[i] != player {
                continue;
            }
            let (range, w) = (self.g.actions(i), self.weight[i]);
            if w > 1e-200 {
                for s in range.clone() {
                    self.logits[s] = (self.logits[s] + eta * alpha * self.reference[s] + eta * self.q[s] / w) / (1.0 + eta * alpha);
                }
                let logits = &mut self.logits[range.clone()];
                let most = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total = logits.iter().map(|l| (l - most).exp()).sum::<f64>().ln() + most;
                logits.iter_mut().for_each(|l| *l = (*l - total).max(-700.0));
            }
            self.weight[i] = 0.0;
            self.q[range].fill(0.0);
        }
    }

    fn play(&mut self, player: u8) {
        for i in (0..self.g.infosets()).filter(|&i| self.g.info_player[i] == player) {
            for s in self.g.actions(i) {
                self.sigma[s] = self.logits[s].exp();
            }
        }
    }

    /// Goes on from `policy`, which is also the copy
    fn restart(&mut self, policy: &[f64]) {
        for (l, p) in self.logits.iter_mut().zip(policy) {
            *l = p.ln().max(-700.0);
        }
        self.copy.copy_from_slice(&self.logits);
        self.mixed = None;
        self.play(0);
        self.play(1);
    }
}

/// The average of the plans with weight 0.99 a pass on the past
struct Average {
    /// Each infoset's own last action before it, as a slot; and an order with it first
    before: Vec<usize>,
    first: Vec<usize>,
    plan: Vec<f64>,
    recent: Vec<f64>,
}

impl Average {
    fn new(g: &GameTree) -> Average {
        let infosets = g.infosets();
        let mut own = vec![[usize::MAX; 2]; g.nodes.len()];
        let mut before = vec![usize::MAX; infosets];
        let mut first = vec![];
        let mut met = vec![false; infosets];
        for (i, n) in g.nodes.iter().enumerate() {
            let mut slot = None;
            if let Kind::Decision(who) = n.kind {
                let infoset = n.infoset as usize;
                if !std::mem::replace(&mut met[infoset], true) {
                    before[infoset] = own[i][who as usize];
                    first.push(infoset);
                }
                slot = Some((who as usize, g.actions(infoset).start));
            }
            for (k, e) in g.edges(i).enumerate() {
                let child = g.children[e] as usize;
                own[child] = own[i];
                if let Some((who, start)) = slot {
                    own[child][who] = start + k;
                }
            }
        }
        Average { before, first, plan: vec![0.0; g.num_actions()], recent: vec![0.0; g.num_actions()] }
    }

    fn add(&mut self, g: &GameTree, sigma: &[f64]) {
        for &i in &self.first {
            let reach = if self.before[i] == usize::MAX { 1.0 } else { self.plan[self.before[i]] };
            for s in g.actions(i) {
                self.plan[s] = reach * sigma[s];
                self.recent[s] = 0.99 * self.recent[s] + self.plan[s];
            }
        }
    }
}

/// Which infoset and passes to show
type Trace = Option<(usize, Vec<u64>)>;

/// PASSES passes with a new average; `at` sees the learner and the average after each
#[allow(clippy::too_many_arguments)]
fn train(l: &mut Learner, average: &mut Average, name: &str, passes: u64, every: u64, batch: u64, settings: impl Fn(u64) -> Settings, trace: &Trace, mut at: impl FnMut(u64, &Learner, &Average)) {
    average.recent.fill(0.0);
    for t in 1..=passes {
        let now = settings(t);
        l.mix(now.share);
        for player in 0..2 {
            if batch == 0 {
                l.exact(player);
            } else {
                for _ in 0..batch {
                    l.sample(0, player);
                }
            }
            let shown = trace.as_ref().filter(|(i, p)| l.g.info_player[*i] == player && p.contains(&t)).map(|(i, _)| *i);
            if let Some(i) = shown {
                let r = l.g.actions(i);
                let q: Vec<f64> = l.q[r.clone()].iter().map(|q| q / l.weight[i]).collect();
                eprint!("{name},{t},{:e},{:e},{:e},{i},{:e},{:?},{:?},{:?},{:?}", now.pull, now.share, now.step, l.weight[i], &l.copy[r.clone()], &l.reference[r.clone()], q, &l.logits[r]);
            }
            l.step(player, now.step, now.pull);
            if let Some(i) = shown {
                eprintln!(",{:?}", &l.logits[l.g.actions(i)]);
            }
            l.play(player);
        }
        if every > 0 && t % every == 0 {
            l.copy.copy_from_slice(&l.logits);
            l.mixed = None;
        }
        average.add(l.g, &l.sigma);
        at(t, l, average);
    }
}

fn main() {
    lower_priority();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut option = |name: &str| args.iter().position(|a| a.starts_with(name)).map(|k| args.remove(k)[name.len()..].to_string());
    let (dump, trace) = (option("dump="), option("trace="));
    let trace: Trace = trace.map(|t| {
        let (i, p) = t.split_once(':').unwrap();
        (i.parse().unwrap(), p.split(',').map(|x| x.parse().unwrap()).collect())
    });
    let args: Vec<&str> = args.iter().map(|a| &a[..]).collect();
    let (what, game, step, pull, share, rest) = match args[..] {
        [w @ "run", g, a, b, c, ref rest @ ..] if rest.len() == 3 => (w, g, a, b, c, rest),
        [w @ "plain", g, a, b, c, ref rest @ ..] if rest.len() == 4 => (w, g, a, b, c, rest),
        [w @ "second", g, a, b, c, ref rest @ ..] if rest.len() == 3 => (w, g, a, b, c, rest),
        _ => {
            eprintln!("t49_easing run|plain|second GAME STEP PULL SHARE ...: see the top of examples/t49_easing.rs");
            std::process::exit(2);
        }
    };
    let base = Settings { step: step.parse().unwrap(), pull: pull.parse().unwrap(), share: share.parse().unwrap() };
    let number = |k: usize| rest[k].parse::<u64>().unwrap();

    let g = games::build(game, 1).unwrap();
    let (low, high) = g.payoff_range();
    let uniform: Vec<f64> = g.uniform();
    let logits: Vec<f64> = uniform.iter().map(|p| p.ln()).collect();
    let (slots, infosets, nodes) = (g.num_actions(), g.infosets(), g.nodes.len());
    let mut l = Learner { g: &g, scale: 2.0 / (high - low), copy: logits.clone(), mixed: None, reference: logits.clone(), logits, sigma: uniform,
        q: vec![0.0; slots], weight: vec![0.0; infosets], reach: vec![0.0; nodes], value: vec![0.0; nodes], rng: 0 };
    let start = |seed: u64| seed.wrapping_mul(0xd134_2543_de82_ef95);
    let mut average = Average::new(&g);
    let mut evaluator = Evaluator::new(&g);
    let mut score = |sigma: &[f64]| evaluator.nash_conv(sigma) / (high - low);

    if what == "plain" {
        l.rng = start(number(2));
        let marks: Vec<u64> = rest[3].split(',').map(|m| m.parse().unwrap()).collect();
        println!("pass,policy,value");
        train(&mut l, &mut average, "plain", *marks.iter().max().unwrap(), number(0), number(1), |_| base, &trace, |t, l, average| {
            if marks.contains(&t) {
                println!("{t},last,{:e}", score(&l.sigma));
                println!("{t},avg,{:e}", score(&behaviour(&g, &average.recent)));
            }
        });
        return;
    }

    println!("what,branch,pass,policy,value");
    if what == "second" {
        l.rng = number(1);
        let policy: Vec<f64> = std::fs::read(rest[2]).unwrap()[..8 * slots].chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        l.restart(&policy);
        train(&mut l, &mut average, "second", HOLD, EVERY, number(0), |_| base, &trace, |t, l, average| {
            if READINGS.contains(&t) {
                println!("second,alone,{t},avg,{:e}", score(&behaviour(&g, &average.recent)));
                println!("second,alone,{t},last,{:e}", score(&l.sigma));
            }
        });
        return;
    }

    let write = |name: &str, policy: &[f64], rng: u64| {
        if let Some(d) = &dump {
            let bytes: Vec<u8> = policy.iter().flat_map(|p| p.to_le_bytes()).chain(rng.to_le_bytes()).collect();
            std::fs::write(format!("{d}/{name}.f64"), bytes).unwrap();
        }
    };
    let batch = number(0);
    l.rng = start(number(1));
    train(&mut l, &mut average, "trunk", TRUNK, EVERY, batch, |_| base, &trace, |_, _, _| {});
    let (trunk, rng) = (behaviour(&g, &average.recent), l.rng);
    println!("trunk,trunk,{TRUNK},avg,{:e}", score(&trunk));
    println!("trunk,trunk,{TRUNK},last,{:e}", score(&l.sigma));
    write("trunk", &trunk, rng);
    for branch in rest[2].split(',') {
        let end = base.eased(branch);
        l.restart(&trunk);
        l.rng = rng;
        train(&mut l, &mut average, &format!("first:{branch}"), FALL, EVERY, batch, |t| base.falling(end, t), &trace, |_, _, _| {});
        let half = behaviour(&g, &average.recent);
        println!("first,{branch},{FALL},avg,{:e}", score(&half));
        println!("first,{branch},{FALL},last,{:e}", score(&l.sigma));
        write(&format!("first-{branch}"), &half, l.rng);
        l.restart(&half);
        train(&mut l, &mut average, &format!("second:{branch}"), HOLD, EVERY, batch, |_| end, &trace, |t, l, average| {
            if READINGS.contains(&t) {
                println!("second,{branch},{t},avg,{:e}", score(&behaviour(&g, &average.recent)));
                println!("second,{branch},{t},last,{:e}", score(&l.sigma));
            }
        });
        let policy = behaviour(&g, &average.recent);
        write(&format!("second-{branch}"), &policy, l.rng);
        if branch == "keep" {
            for (stage, gap) in gaps(&mut l, &mut average, &policy).into_iter().enumerate() {
                println!("gap,keep,{stage},avg,{gap:e}");
            }
        }
    }
}

/// The mean difference between the two actions' values when both play `policy`, weighted by reach: over all infosets, then by stage
fn gaps(l: &mut Learner, average: &mut Average, policy: &[f64]) -> Vec<f64> {
    let g = l.g;
    l.sigma.copy_from_slice(policy);
    l.exact(0);
    l.exact(1);
    average.add(g, policy); // for `plan`: how likely a player's own moves are to get there
    let mut stage = vec![1; g.infosets()];
    let mut of_slot = vec![0; g.num_actions()];
    let mut sums = vec![(0.0, 0.0)];
    for &i in &average.first {
        let r = g.actions(i);
        assert_eq!(r.len(), 2);
        let own = if average.before[i] == usize::MAX { 1.0 } else {
            stage[i] = of_slot[average.before[i]] + 1;
            average.plan[average.before[i]]
        };
        of_slot[r.clone()].fill(stage[i]);
        sums.resize(sums.len().max(stage[i] + 1), (0.0, 0.0));
        if l.weight[i] > 1e-200 {
            let gap = ((l.q[r.start] - l.q[r.start + 1]) / l.weight[i]).abs();
            for k in [0, stage[i]] {
                sums[k].0 += own * l.weight[i] * gap;
                sums[k].1 += own * l.weight[i];
            }
        }
    }
    l.q.fill(0.0);
    l.weight.fill(0.0);
    sums.iter().map(|(x, w)| x / w).collect()
}

/// The policy a plan (reach times probability, per action) plays
fn behaviour(g: &GameTree, plan: &[f64]) -> Vec<f64> {
    let mut sigma = plan.to_vec();
    for i in 0..g.infosets() {
        let range = g.actions(i);
        let (total, n) = (plan[range.clone()].iter().sum::<f64>(), range.len() as f64);
        sigma[range].iter_mut().for_each(|p| *p = if total > 0.0 { *p / total } else { 1.0 / n });
    }
    sigma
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
