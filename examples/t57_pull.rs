//! Topic 57: easing, keeping or tightening the pull at the end of training, in tables. Topic 49's program (t49_easing.rs) with other
//! branches, two trunks in one run and averages that begin as the policy a part starts from. The learner is copied from there unchanged.
//!
//!     t57_pull run    GAME STEP PULL SHARE BATCH SEED BRANCHES [trunks=800:100,3200:1000] [dump=DIR] [trace=INFOSET:PASS,PASS,...]
//!     t57_pull like49 GAME STEP PULL SHARE BATCH SEED BRANCHES [dump=DIR] [trace=...]
//!
//! At each infoset, new policy ~ (policy * reference^(STEP a) * e^(STEP q))^(1 / (1 + STEP a)), a = the pull, q = the actions' values given
//! that the infoset was reached (payoffs times 2 / range). The reference is the stored copy of the policy, mixed with a SHARE of uniform
//! play anew in every pass. BATCH 0 takes exact values; K the mean over K external-sampling traversals a player and pass, and leaves alone
//! infosets that weren't visited. There is a new copy after every 100th pass of a part.
//!
//! `run`: one trunk from uniform play, as long as the longest of `trunks` (PASSES:REST,...). Branches go off after each of its PASSES, all from
//! the trunk's average at that point, which is also the copy, and with the trunk's random state there; the trunk itself goes on untouched.
//!   change, 200 passes: the pull goes in a straight line from PULL in pass 1 to its end value in pass 200;
//!   rest, REST passes at the end value, from the branch's own average after the change, which is also the copy.
//! Branches: keep; ease (pull to a fifth); tighten (pull times four).
//!
//! AVERAGES of reach-weighted plans, weight 0.99 a pass on the past. `begun`: begins as the policy its part starts from, with the weight that all
//! passes since ever would have (in the trunk as the policy is after pass 100). It makes the starting policies of the parts. `empty`: begins
//! with nothing, as in topic 49. It is only read.
//!
//! Prints after,part,branch,pass,policy,value every 20 passes: `after` is the trunk's length at the branching (0: the trunk itself), `part` trunk,
//! change or rest, `pass` counts within the part, `policy` begun, empty or last, `value` NashConv over the payoff range.
//! dump=DIR writes the policies at the end of a part as f64 and the random state there as u64, little-endian: AFTER-PART-BRANCH-POLICY.f64.
//! trace=I:P prints to stderr what the update used at infoset I in passes P of every part.
//!
//! `like49` does what `t49_easing run` did, and prints it in the same words: a trunk of 800 passes, 100 passes of rest, the parts start from the
//! average that began empty; branches keep, pull, share (to 0.5%, by a constant factor a pass), pull+share, pull+step (both to a fifth).

use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::tree::{Evaluator, GameTree, Kind};
use std::fmt::Write;

const EVERY: u64 = 100;
const CHANGE: u64 = 200;
const READ: u64 = 20;
/// The trunk's `begun` average begins after this pass
const BEGIN: u64 = 100;
const LAST_SHARE: f64 = 0.005;

#[derive(Clone, Copy)]
struct Settings {
    step: f64,
    pull: f64,
    share: f64,
}

impl Settings {
    /// Where a branch ends
    fn end(self, branch: &str) -> Settings {
        let Settings { step, pull, share } = self;
        match branch {
            "keep" => self,
            "ease" | "pull" => Settings { pull: pull / 5.0, ..self },
            "tighten" => Settings { pull: pull * 4.0, ..self },
            "share" => Settings { share: LAST_SHARE, ..self },
            "pull+share" => Settings { step, pull: pull / 5.0, share: LAST_SHARE },
            "pull+step" => Settings { step: step / 5.0, pull: pull / 5.0, share },
            _ => panic!("no branch {branch}"),
        }
    }

    /// Pass T of the change: these settings in pass 1, `end` in pass CHANGE
    fn changing(self, end: Settings, t: u64) -> Settings {
        if t == CHANGE {
            return end;
        }
        let f = (t - 1) as f64 / (CHANGE - 1) as f64;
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

/// The averages of the plans with weight 0.99 a pass on the past
struct Averages {
    /// Each infoset's own last action before it, as a slot; and an order with it first
    before: Vec<usize>,
    first: Vec<usize>,
    plan: Vec<f64>,
    empty: Vec<f64>,
    /// None until it has begun
    begun: Option<Vec<f64>>,
}

impl Averages {
    fn new(g: &GameTree) -> Averages {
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
        Averages { before, first, plan: vec![0.0; g.num_actions()], empty: vec![0.0; g.num_actions()], begun: None }
    }

    /// `plan`: how likely a player's own moves are to take each action
    fn plans(&mut self, g: &GameTree, sigma: &[f64]) {
        for &i in &self.first {
            let reach = if self.before[i] == usize::MAX { 1.0 } else { self.plan[self.before[i]] };
            for s in g.actions(i) {
                self.plan[s] = reach * sigma[s];
            }
        }
    }

    fn forget(&mut self) {
        self.empty.fill(0.0);
        self.begun = None;
    }

    /// `begun` begins as `policy`, with the weight 1 + 0.99 + 0.99^2 + ... = 100
    fn begin(&mut self, g: &GameTree, policy: &[f64]) {
        self.plans(g, policy);
        self.begun = Some(self.plan.iter().map(|p| 100.0 * p).collect());
    }

    fn add(&mut self, g: &GameTree, sigma: &[f64]) {
        self.plans(g, sigma);
        for average in [Some(&mut self.empty), self.begun.as_mut()].into_iter().flatten() {
            for (a, p) in average.iter_mut().zip(&self.plan) {
                *a = 0.99 * *a + p;
            }
        }
    }
}

/// Which infoset and passes to show
type Trace = Option<(usize, Vec<u64>)>;

/// PASSES passes; `at` sees the learner and the averages after each. START is the policy that `begun` begins with; None is the trunk, where it
/// begins after pass BEGIN as the policy is then
#[allow(clippy::too_many_arguments)]
fn train(l: &mut Learner, averages: &mut Averages, name: &str, passes: u64, start: Option<&[f64]>, batch: u64, settings: impl Fn(u64) -> Settings, trace: &Trace, mut at: impl FnMut(u64, &Learner, &Averages)) {
    averages.forget();
    if let Some(policy) = start {
        averages.begin(l.g, policy);
    }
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
        if t % EVERY == 0 {
            l.copy.copy_from_slice(&l.logits);
            l.mixed = None;
        }
        averages.add(l.g, &l.sigma);
        if start.is_none() && t == BEGIN {
            averages.begin(l.g, &l.sigma);
        }
        at(t, l, averages);
    }
}

/// Where branches go off
struct Start {
    after: u64,
    rest: u64,
    policy: Vec<f64>,
    rng: u64,
}

fn main() {
    lower_priority();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut option = |name: &str| args.iter().position(|a| a.starts_with(name)).map(|k| args.remove(k)[name.len()..].to_string());
    let (dump, trace, trunks) = (option("dump="), option("trace="), option("trunks="));
    let trace: Trace = trace.map(|t| {
        let (i, p) = t.split_once(':').unwrap();
        (i.parse().unwrap(), p.split(',').map(|x| x.parse().unwrap()).collect())
    });
    let args: Vec<&str> = args.iter().map(|a| &a[..]).collect();
    let (like49, game, step, pull, share, batch, seed, branches) = match args[..] {
        ["run", g, a, b, c, k, s, w] => (false, g, a, b, c, k, s, w),
        ["like49", g, a, b, c, k, s, w] if trunks.is_none() => (true, g, a, b, c, k, s, w),
        _ => {
            eprintln!("t57_pull run|like49 GAME STEP PULL SHARE BATCH SEED BRANCHES ...: see the top of examples/t57_pull.rs");
            std::process::exit(2);
        }
    };
    let base = Settings { step: step.parse().unwrap(), pull: pull.parse().unwrap(), share: share.parse().unwrap() };
    let (batch, seed) = (batch.parse::<u64>().unwrap(), seed.parse::<u64>().unwrap());
    let trunks = trunks.unwrap_or(if like49 { "800:100" } else { "800:100,3200:1000" }.to_string());
    let trunks: Vec<(u64, u64)> = trunks.split(',').map(|x| x.split_once(':').unwrap()).map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).collect();
    assert!(trunks.iter().all(|x| x.0 >= BEGIN));

    let g = games::build(game, 1).unwrap();
    let (low, high) = g.payoff_range();
    let uniform: Vec<f64> = g.uniform();
    let logits: Vec<f64> = uniform.iter().map(|p| p.ln()).collect();
    let (slots, infosets, nodes) = (g.num_actions(), g.infosets(), g.nodes.len());
    let mut l = Learner { g: &g, scale: 2.0 / (high - low), copy: logits.clone(), mixed: None, reference: logits.clone(), logits, sigma: uniform,
        q: vec![0.0; slots], weight: vec![0.0; infosets], reach: vec![0.0; nodes], value: vec![0.0; nodes], rng: seed.wrapping_mul(0xd134_2543_de82_ef95) };
    let mut averages = Averages::new(&g);
    let mut evaluator = Evaluator::new(&g);

    // The average that makes the starting policies
    let start_of = |a: &Averages| behaviour(&g, if like49 { &a.empty } else { a.begun.as_ref().unwrap() });
    let mut out = String::from(if like49 { "what,branch,pass,policy,value\n" } else { "after,part,branch,pass,policy,value\n" });
    let mut read = |out: &mut String, after: u64, part: &str, branch: &str, t: u64, l: &Learner, a: &Averages| {
        let mut score = |sigma: &[f64]| evaluator.nash_conv(sigma) / (high - low);
        if !like49 {
            if let Some(begun) = &a.begun {
                writeln!(out, "{after},{part},{branch},{t},begun,{:e}", score(&behaviour(&g, begun))).unwrap();
            }
            writeln!(out, "{after},{part},{branch},{t},empty,{:e}", score(&behaviour(&g, &a.empty))).unwrap();
            writeln!(out, "{after},{part},{branch},{t},last,{:e}", score(&l.sigma)).unwrap();
        } else if part == "rest" || part == "change" && t == CHANGE || part == "trunk" && t == trunks[0].0 {
            let what = match part {
                "change" => "first",
                "rest" => "second",
                _ => "trunk",
            };
            writeln!(out, "{what},{branch},{t},avg,{:e}", score(&behaviour(&g, &a.empty))).unwrap();
            writeln!(out, "{what},{branch},{t},last,{:e}", score(&l.sigma)).unwrap();
        }
    };
    let write = |after: u64, part: &str, branch: &str, l: &Learner, a: &Averages| {
        if let Some(d) = &dump {
            for (name, policy) in [("begun", behaviour(&g, a.begun.as_ref().unwrap())), ("empty", behaviour(&g, &a.empty)), ("last", l.sigma.clone())] {
                let bytes: Vec<u8> = policy.iter().flat_map(|p| p.to_le_bytes()).chain(l.rng.to_le_bytes()).collect();
                std::fs::write(format!("{d}/{after}-{part}-{branch}-{name}.f64"), bytes).unwrap();
            }
        }
    };

    let mut starts: Vec<Start> = vec![];
    train(&mut l, &mut averages, "trunk", trunks.iter().map(|x| x.0).max().unwrap(), None, batch, |_| base, &trace, |t, l, a| {
        if t % READ == 0 {
            read(&mut out, 0, "trunk", "trunk", t, l, a);
        }
        for &(after, rest) in trunks.iter().filter(|x| x.0 == t) {
            starts.push(Start { after, rest, policy: start_of(a), rng: l.rng });
            write(after, "trunk", "trunk", l, a);
        }
    });
    for Start { after, rest, policy, rng } in &starts {
        for branch in branches.split(',') {
            let end = base.end(branch);
            l.restart(policy);
            l.rng = *rng;
            train(&mut l, &mut averages, &format!("{after}:change:{branch}"), CHANGE, Some(policy), batch, |t| base.changing(end, t), &trace, |t, l, a| {
                if t % READ == 0 {
                    read(&mut out, *after, "change", branch, t, l, a);
                }
            });
            write(*after, "change", branch, &l, &averages);
            let half = start_of(&averages);
            l.restart(&half);
            train(&mut l, &mut averages, &format!("{after}:rest:{branch}"), *rest, Some(&half), batch, |_| end, &trace, |t, l, a| {
                if t % READ == 0 {
                    read(&mut out, *after, "rest", branch, t, l, a);
                }
            });
            write(*after, "rest", branch, &l, &averages);
            if like49 && branch == "keep" {
                let policy = start_of(&averages);
                for (stage, gap) in gaps(&mut l, &mut averages, &policy).into_iter().enumerate() {
                    writeln!(out, "gap,keep,{stage},avg,{gap:e}").unwrap();
                }
            }
        }
    }
    print!("{out}");
}

/// Topic 49's, for `like49`: the mean difference between the two actions' values when both play `policy`, weighted by reach: over all infosets,
/// then by stage
fn gaps(l: &mut Learner, averages: &mut Averages, policy: &[f64]) -> Vec<f64> {
    let g = l.g;
    l.sigma.copy_from_slice(policy);
    l.exact(0);
    l.exact(1);
    averages.plans(g, policy);
    let mut stage = vec![1; g.infosets()];
    let mut of_slot = vec![0; g.num_actions()];
    let mut sums = vec![(0.0, 0.0)];
    for &i in &averages.first {
        let r = g.actions(i);
        assert_eq!(r.len(), 2);
        let own = if averages.before[i] == usize::MAX { 1.0 } else {
            stage[i] = of_slot[averages.before[i]] + 1;
            averages.plan[averages.before[i]]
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
