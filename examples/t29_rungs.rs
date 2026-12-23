//! Topic 29, rungs 1 and 2: mirror descent pulled towards a reference that is copied from
//! the policy every EVERY passes, tabular, exact or from sampled play
//!
//!     t29_rungs GAME ETA ALPHA EVERY PULL ORDER PASSES BATCH SEED MARKS
//!
//! At each infoset, new policy ~ (policy * reference^(ETA a) * e^(ETA q))^(1 / (1 + ETA a)),
//! with q the actions' values given that the infoset was reached (payoffs times 2 / range)
//! and a = ALPHA (PULL `hold`) or ALPHA (1 - t / PASSES) in pass t (`fade`). The reference
//! starts uniform; EVERY 0 never copies it. ORDER `turns`: player 1 updates, then player 2
//! against the new policy; `together`: both against the old ones. BATCH 0 takes exact
//! values; K takes the mean over the visits of K external-sampling traversals per player
//! and pass, and leaves alone infosets that weren't visited. Log-probabilities stop at -700.
//!
//! For each budget T of MARKS (comma-separated) and each of the last policy, the mean one
//! and one with weight 0.99 per pass on the past (both of reach-weighted plans), prints
//!     budget,policy,level,before,at
//! level: the geometric mean of NashConv over the payoff range at every 7th pass of the last
//! fifth of T; before: the same for the fifth before it; at: NashConv after T passes.

use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::tree::{Evaluator, GameTree, Kind};

struct Learner<'g> {
    g: &'g GameTree,
    scale: f64,
    logits: Vec<f64>,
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
}

fn main() {
    lower_priority();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [game, eta, alpha, every, pull, order, passes, batch, seed, marks] = &args[..] else {
        eprintln!("t29_rungs GAME ETA ALPHA EVERY hold|fade turns|together PASSES BATCH SEED MARKS");
        std::process::exit(2);
    };
    let g = games::build(game, 1).unwrap();
    let (eta, alpha): (f64, f64) = (eta.parse().unwrap(), alpha.parse().unwrap());
    let (every, passes, batch, seed): (u64, u64, u64, u64) = (every.parse().unwrap(), passes.parse().unwrap(), batch.parse().unwrap(), seed.parse().unwrap());
    let marks: Vec<u64> = marks.split(',').map(|m| m.parse().unwrap()).collect();
    assert!(["hold", "fade"].contains(&&pull[..]) && ["turns", "together"].contains(&&order[..]) && marks.iter().all(|&m| m <= passes));
    let (low, high) = g.payoff_range();
    let uniform: Vec<f64> = g.uniform();
    let logits: Vec<f64> = uniform.iter().map(|p| p.ln()).collect();
    let (slots, infosets, nodes) = (g.num_actions(), g.infosets(), g.nodes.len());
    let mut l = Learner { g: &g, scale: 2.0 / (high - low), reference: logits.clone(), logits, sigma: uniform, q: vec![0.0; slots], weight: vec![0.0; infosets],
        reach: vec![0.0; nodes], value: vec![0.0; nodes], rng: seed.wrapping_mul(0xd134_2543_de82_ef95) };

    // each infoset's own last action before it, as a slot; and an order with it first
    let mut own = vec![[usize::MAX; 2]; nodes];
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

    let mut evaluator = Evaluator::new(&g);
    let (mut plan, mut mean, mut recent) = (vec![0.0; slots], vec![0.0; slots], vec![0.0; slots]);
    // per mark and policy: sums of log NashConv and counts, in the last fifth and the one before
    let mut sums = vec![[[(0.0, 0u32); 2]; 3]; marks.len()];
    println!("budget,policy,level,before,at");
    for t in 1..=passes {
        let a = if pull == "fade" { alpha * (1.0 - t as f64 / passes as f64) } else { alpha };
        for player in 0..2 {
            if batch == 0 {
                l.exact(player);
            } else {
                for _ in 0..batch {
                    l.sample(0, player);
                }
            }
            l.step(player, eta, a);
            if order == "turns" {
                l.play(player);
            }
        }
        if order == "together" {
            l.play(0);
            l.play(1);
        }
        if every > 0 && t % every == 0 {
            l.reference.copy_from_slice(&l.logits);
        }
        for &i in &first {
            let reach = if before[i] == usize::MAX { 1.0 } else { plan[before[i]] };
            for s in g.actions(i) {
                plan[s] = reach * l.sigma[s];
                mean[s] += plan[s];
                recent[s] = 0.99 * recent[s] + plan[s];
            }
        }
        // which fifth of each mark's passes this is, counted from the end
        let fifth = |m: u64| if t > m { None } else { Some(5 * (m - t) / m).filter(|&f| f < 2) };
        if marks.contains(&t) || t % 7 == 0 && marks.iter().any(|&m| fifth(m).is_some()) {
            let nc = [l.sigma.clone(), behaviour(&g, &mean), behaviour(&g, &recent)].map(|s| evaluator.nash_conv(&s) / (high - low));
            for (sum, &m) in sums.iter_mut().zip(&marks) {
                for (k, name) in ["last", "mean", "recent"].iter().enumerate() {
                    if let Some(f) = fifth(m).filter(|_| t % 7 == 0) {
                        sum[k][f as usize].0 += nc[k].max(1e-17).ln();
                        sum[k][f as usize].1 += 1;
                    }
                    if m == t {
                        let [level, earlier] = sum[k].map(|(s, n)| (s / n as f64).exp());
                        println!("{},{},{:e},{:e},{:e}", m, name, level, earlier, nc[k]);
                    }
                }
            }
        }
    }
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
