// Topic T56: sampled CFR that reads its own error from its own summed regrets. Page: topics/theory/side-3/T56.md (docs repository).
//   rustc --edition 2021 -C opt-level=3 -C target-cpu=x86-64-v3 -o F:/claude-hdd-scratch/theory/T56/bin/run.exe experiments/th56_run.rs
//   run TREE ARM[,ARM...] LOOKS SEED RUNS [quick]      LOOKS: visits (nodes visited over nodes of the tree), or t20000: traversals of both players together. quick: without the fresh sampled best answers
//   run TREE full LOOKS                                half prediction (pdcfr+/guess:cur:1:0.5) in full passes, LOOKS: numbers of passes
// The loop, the draws and the rule follow experiments/th5f_sampler.rs, which gives the lab's numbers. TREE: a file that `lab export` wrote.
// ARM  today   dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10
//      two     the same, but odd and even holds have even sequences of their own at every node
//      ci      today's call with independent draws                      ci+pl  the same with plain sums and averages
//      es      cfr --est es --batch 1 (plain sums and averages, no baseline, independent draws)
//      bare    today's call without the sums for the reading (for its cost in seconds)
//      none    today's call without luck: every draw's outcomes, by their chances (for checks)       none+pl
// A look comes after the first whole number of rounds (4 holds a player) that reaches it, so both halves hold the same number of holds. With t: exactly there.
// A line for each run and look, separated by blanks:
//   arm seed look traversals nodes | gain1 gain2 (what best answers win against the average, exactly, from a walk over the tree) | told1 told2 (the same, read from the told sums)
//   | half1 half2 (mean of the readings of the two halves, each doubled) | cross1 cross2 (best plan by one half, scored by the other, mean of both ways)
//   | size (positive sums over T) | bound (sum over places of the largest told sum over T, if positive) | places met, of all
//   | online1 online2 (what best answers win by the told sums, with the game's own told value in place of the average's: the online gap of stochastic optimization, Lan and others 2012; only the sum of both means anything)
//   | fresh1 fresh2 cross1 cross2 nodes (best answers to the average from fresh samples of about as many nodes: read as told, and crosswise) | seconds: run, one reading, one exact scoring, fresh
use std::fs;
use std::time::Instant;
const NONE: u32 = u32::MAX;
const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

struct Rng([u64; 4]);
impl Rng {
    fn new(seed: u64) -> Rng {
        let mut x = seed;
        let mut next = || { x = x.wrapping_add(STEP); let mut z = x; z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); z ^ (z >> 31) };
        Rng([next(), next(), next(), next()])
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = s[3].rotate_left(45);
        r
    }
}
fn unit(x: u64) -> f64 { (x >> 11) as f64 / (1u64 << 53) as f64 }
fn pick(mut x: f64, p: &[f64]) -> usize {
    let mut last = p.len() - 1;
    for (i, &q) in p.iter().enumerate() { if q > 0.0 { if x < q { return i; } x -= q; last = i; } }
    last
}

struct Tree { kind: Vec<u8>, first: Vec<u32>, edges: Vec<u32>, info: Vec<u32>, value: Vec<f64>, child: Vec<u32>, prob: Vec<f64>, owner: Vec<u8>, at: Vec<usize>, slots: usize,
    above: Vec<u32>, last: Vec<[u32; 2]>, order: Vec<usize> }           // above: a place's last own move before it. last: each player's last move on the way to a node. order: places, earlier ones first
fn load(path: &str) -> Tree {
    let b = fs::read(path).unwrap();
    assert!(&b[..8] == b"CFRTREE1");
    let q = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
    let d = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let f = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let (letters, n, e, m) = (q(8), q(16), q(24), q(32));
    let mut p = 40 + letters;
    let (mut kind, mut edges, mut info, mut value, mut first, mut sum) = (vec![], vec![], vec![], vec![], vec![], 0);
    for _ in 0..n { kind.push(b[p]); edges.push(d(p + 1)); info.push(d(p + 5)); value.push(f(p + 9)); first.push(sum); sum += d(p + 1); p += 17; }
    let child: Vec<u32> = (0..e).map(|i| d(p + 4 * i)).collect(); p += 4 * e;
    let prob: Vec<f64> = (0..e).map(|i| f(p + 8 * i)).collect(); p += 8 * e;
    let owner = b[p..p + m].to_vec();
    let mut count = vec![0; m];
    for h in 0..n { if kind[h] >= 2 { count[info[h] as usize] = edges[h] as usize; } }
    let mut at = vec![0; m + 1];
    for i in 0..m { at[i + 1] = at[i] + count[i]; }
    let (mut last, mut above, mut depth) = (vec![[NONE; 2]; n], vec![NONE; m], vec![0; m]);
    for h in 0..n {
        let l = last[h];
        if kind[h] >= 2 { above[info[h] as usize] = l[kind[h] as usize - 2]; }
        for a in 0..edges[h] { let c = child[(first[h] + a) as usize] as usize; assert!(c > h); last[c] = l; if kind[h] >= 2 { last[c][kind[h] as usize - 2] = at[info[h] as usize] as u32 + a; } }
    }
    let mut place = vec![0; at[m]];
    for i in 0..m { for s in at[i]..at[i + 1] { place[s] = i; } }
    for i in 0..m { let mut j = i; while above[j] != NONE { j = place[above[j] as usize]; depth[i] += 1; } }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| depth[i]);
    Tree { kind, first, edges, info, value, child, prob, owner, slots: at[m], at, above, last, order }
}

#[derive(Clone, Copy, PartialEq)]
enum Draw { Even, Alone, All }
#[derive(Clone, Copy)]
struct Arm { draw: Draw, base: bool, hold: u64, tick: u64, plain: bool, two: bool, bare: bool }
fn arm(text: &str) -> Arm {
    let mut a = Arm { draw: Draw::Even, base: true, hold: 10, tick: 1000, plain: false, two: false, bare: false };
    for s in text.split('+') {
        match s { "today" => (), "two" => a.two = true, "bare" => a.bare = true, "ci" => a.draw = Draw::Alone, "none" => a.draw = Draw::All, "pl" => a.plain = true, "es" => a = Arm { draw: Draw::Alone, base: false, hold: 1, tick: 1, plain: true, two: false, bare: false }, _ => panic!("{}", s) }
    }
    a
}

struct Run<'a> {
    t: &'a Tree, a: Arm, rng: Rng, point: Vec<u64>, base: Vec<f64>, r: Vec<f64>, clock: Vec<u32>, avg: Vec<f64>, held: Vec<f64>, told: [Vec<f64>; 2], touched: Vec<u32>, mark: Vec<bool>, met: Vec<bool>,
    logs: [Vec<f64>; 2], now: u32, weight: f64, nodes: u64, half: usize, mass: [[f64; 2]; 2], worth: [[f64; 2]; 2], play: Option<&'a [f64]>, steps: u64,
}
impl<'a> Run<'a> {
    // play: hold these strategies for ever (then nothing is learned, and only the told sums grow)
    fn new(t: &'a Tree, a: Arm, seed: u64, play: Option<&'a [f64]>) -> Run<'a> {
        let (n, m, s) = (t.kind.len(), t.owner.len(), t.slots);
        let mut point = vec![0; if a.draw == Draw::Even { 2 * n * (1 + a.two as usize) } else { 0 }];
        let mut z = Rng::new(seed ^ 0x6576_656e_6472_6177);
        for part in 0..point.len() / (2 * n) { for chance in [true, false] { for i in 0..2 * n { let k = t.kind[i % n]; if k > 0 && (k == 1) == chance { point[2 * n * part + i] = z.next(); } } } }
        Run { t, a, rng: Rng::new(seed), point, base: vec![0.0; if a.base { t.child.len() } else { 0 }], r: vec![0.0; s], clock: vec![0; m], avg: vec![0.0; s], held: vec![0.0; s], told: [vec![0.0; s], vec![0.0; s]], touched: vec![], mark: vec![false; m], met: vec![false; m],
            logs: [vec![0.0; 2], vec![0.0; 2]], now: 1, weight: 1.0, nodes: 0, half: 0, mass: [[0.0; 2]; 2], worth: [[0.0; 2]; 2], play, steps: 0 }
    }
    fn strategy(&mut self, i: usize, out: &mut [f64]) {
        let at = self.t.at[i];
        if let Some(p) = self.play { out.copy_from_slice(&p[at..at + out.len()]); return; }
        let e = out.len();
        if !self.a.plain && self.clock[i] != self.now {
            let last = self.clock[i] as usize;
            self.clock[i] = self.now;
            if last > 0 {
                let f = |l: &Vec<f64>| (l[self.now as usize] - l[last]).exp();
                let (p, q) = (f(&self.logs[0]), f(&self.logs[1]));
                for r in &mut self.r[at..at + e] { *r *= if *r > 0.0 { p } else { q }; }
            }
        }
        let mut sum = 0.0;
        for a in 0..e { out[a] = self.r[at + a].max(0.0); sum += out[a]; }
        for o in out.iter_mut() { *o = if sum > 0.0 { *o / sum } else { 1.0 / e as f64 }; }
    }
    // value for player 1 below h on a traversal of player me. q: the chance of the draws that were added up, not made
    fn go(&mut self, h: usize, me: usize, q: f64) -> f64 {
        let t = self.t;
        self.nodes += 1;
        let (k, e, f) = (t.kind[h], t.edges[h] as usize, t.first[h] as usize);
        if k == 0 { return t.value[h]; }
        let mut mine = [0.0f64; 32];
        let at = if k == 1 { 0 } else { let i = t.info[h] as usize; self.strategy(i, &mut mine[..e]); t.at[i] };
        let s = if k == 1 { &t.prob[f..f + e] } else { &mine[..e] };
        if k == 1 || k as usize != 2 + me {
            if k > 1 { for a in 0..e { self.avg[at + a] += self.weight * q * s[a]; } }
            let x = match self.a.draw {
                Draw::All => { let mut v = 0.0; for a in 0..e { if s[a] > 0.0 { v += s[a] * self.go(t.child[f + a] as usize, me, q * s[a]); } } return v; }
                Draw::Alone => unit(self.rng.next()),
                Draw::Even => { let j = h + t.kind.len() * (me + if self.a.two { 2 * self.half } else { 0 }); let x = self.point[j]; self.point[j] = x.wrapping_add(STEP); unit(x) }
            };
            let c = pick(x, s);
            let v = self.go(t.child[f + c] as usize, me, q);
            if !self.a.base { return v; }
            let mean: f64 = (0..e).map(|a| s[a] * self.base[f + a]).sum();
            return mean + v - std::mem::replace(&mut self.base[f + c], v);
        }
        let mut v = [0.0f64; 32];
        for a in 0..e { v[a] = self.go(t.child[f + a] as usize, me, q); if self.a.base { self.base[f + a] = v[a]; } }
        let mean: f64 = (0..e).map(|a| s[a] * v[a]).sum();
        let sign = if me == 0 { q } else { -q };
        let i = t.info[h] as usize;
        if !self.mark[i] { self.mark[i] = true; self.touched.push(i as u32); }
        for a in 0..e { self.held[at + a] += sign * (v[a] - mean); }
        mean
    }
    fn hold(&mut self) {
        let (hold, me) = (self.a.hold, (self.steps / self.a.hold % 2) as usize);
        self.half = (self.steps / self.a.hold / 2 % 2) as usize;
        if !self.a.plain {
            self.now = (self.steps / (2 * self.a.tick)) as u32 + 1; self.weight = self.now as f64;
            while self.logs[0].len() <= self.now as usize { for (l, e) in self.logs.iter_mut().zip([2.0f64, 0.5]) { let s = (l.len() - 1) as f64; l.push(l[l.len() - 1] - s.powf(-e).ln_1p()); } }   // l[t]: sum of ln(s^e / (s^e + 1)) over s < t
        }
        let mut v = 0.0;
        if self.a.draw == Draw::All { v = hold as f64 * self.go(0, me, hold as f64); } else { for _ in 0..hold { v += self.go(0, me, 1.0); } }                                                                      // without luck one walk stands for the whole hold
        self.steps += hold;
        self.mass[me][self.half] += self.weight * hold as f64;
        self.worth[me][self.half] += self.weight * v;
        while let Some(i) = self.touched.pop() {
            let i = i as usize;
            self.mark[i] = false; self.met[i] = true;
            for a in self.t.at[i]..self.t.at[i + 1] { let x = std::mem::take(&mut self.held[a]); if !self.a.bare { self.told[self.half][a] += self.weight * x; } self.r[a] += x; }
        }
    }
}
fn average(t: &Tree, sums: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; t.slots];
    for i in 0..t.owner.len() {
        let sum: f64 = sums[t.at[i]..t.at[i + 1]].iter().sum();
        for a in t.at[i]..t.at[i + 1] { out[a] = if sum > 0.0 { sums[a] / sum } else { 1.0 / (t.at[i + 1] - t.at[i]) as f64 }; }
    }
    out
}
// what both players' best answers win against the strategies s, by walks over the whole tree, and player 1's value of s
fn exact(t: &Tree, s: &[f64]) -> [f64; 3] {
    let n = t.kind.len();
    let mut out = [0.0; 3];
    for me in 0..2 {
        let (mut reach, mut worth, mut start) = (vec![0.0f64; n], vec![0.0; t.slots], 0.0);
        reach[0] = 1.0;
        for h in 0..n {
            let (f, r, k) = (t.first[h] as usize, reach[h], t.kind[h]);
            if r == 0.0 { continue; }
            if k == 0 { let v = r * if me == 0 { t.value[h] } else { -t.value[h] }; if t.last[h][me] == NONE { start += v; } else { worth[t.last[h][me] as usize] += v; } }
            else if k as usize == 2 + me { for a in 0..t.edges[h] as usize { reach[t.child[f + a] as usize] = r; } }
            else { let p = if k == 1 { &t.prob[f..] } else { &s[t.at[t.info[h] as usize]..] }; for a in 0..t.edges[h] as usize { reach[t.child[f + a] as usize] = r * p[a]; } }
        }
        let mut own = if me == 0 { worth.clone() } else { vec![] };
        let begin = start;
        for &i in t.order.iter().rev() {
            if t.owner[i] as usize != me { continue; }
            let v = worth[t.at[i]..t.at[i + 1]].iter().copied().fold(f64::MIN, f64::max);
            if t.above[i] == NONE { start += v; } else { worth[t.above[i] as usize] += v; }
        }
        out[me] = start;
        if me == 0 {
            out[2] = begin;
            for &i in t.order.iter().rev() { if t.owner[i] == 0 { let v: f64 = (t.at[i]..t.at[i + 1]).map(|a| s[a] * own[a]).sum(); if t.above[i] == NONE { out[2] += v; } else { own[t.above[i] as usize] += v; } } }
        }
    }
    out
}
// THE READING. For each player: what the best plan would have won by these sums, less what the average itself would have, later places included. One walk over the places
fn reading(t: &Tree, sums: &[f64], q: &[f64], w: &mut Vec<f64>, u: &mut Vec<f64>) -> [f64; 2] {
    w.clear(); w.extend_from_slice(sums);
    u.clear(); u.extend_from_slice(sums);
    let mut out = [0.0; 2];
    for &i in t.order.iter().rev() {
        let (mut top, mut own) = (f64::MIN, 0.0);
        for a in t.at[i]..t.at[i + 1] { top = top.max(w[a]); own += q[a] * u[a]; }
        if t.above[i] == NONE { out[t.owner[i] as usize] += top - own; } else { w[t.above[i] as usize] += top; u[t.above[i] as usize] += own; }
    }
    out
}
// the best plan by the sums `by`, scored with the sums `on`, less what the average has there. Where `by` prefers nothing, the plan is the average
fn crosswise(t: &Tree, by: &[f64], on: &[f64], q: &[f64]) -> [f64; 2] {
    let (mut w, mut x, mut u) = (by.to_vec(), on.to_vec(), on.to_vec());
    let mut out = [0.0; 2];
    for &i in t.order.iter().rev() {
        let (all, mut b) = (t.at[i]..t.at[i + 1], t.at[i]);
        for a in all.clone() { if w[a] > w[b] { b = a; } }
        let level = all.clone().all(|a| w[a] == w[b]);
        let (top, score) = (w[b], if level { all.clone().map(|a| q[a] * x[a]).sum() } else { x[b] });
        let own: f64 = all.map(|a| q[a] * u[a]).sum();
        if t.above[i] == NONE { out[t.owner[i] as usize] += score - own; } else { let j = t.above[i] as usize; w[j] += top; x[j] += score; u[j] += own; }
    }
    out
}
// the largest sums of regrets a plan has, for each player (needs no average)
fn top(t: &Tree, sums: &[f64]) -> [f64; 2] {
    let mut w = sums.to_vec();
    let mut out = [0.0; 2];
    for &i in t.order.iter().rev() {
        let x = w[t.at[i]..t.at[i + 1]].iter().copied().fold(f64::MIN, f64::max);
        if t.above[i] == NONE { out[t.owner[i] as usize] += x; } else { w[t.above[i] as usize] += x; }
    }
    out
}
// told, halves doubled, crosswise: each for player 1 and 2, as payoffs a traversal
fn read(t: &Tree, z: &Run, q: &[f64]) -> [[f64; 2]; 3] {
    let (mut w, mut u) = (vec![], vec![]);
    let all: Vec<f64> = z.told[0].iter().zip(&z.told[1]).map(|(a, b)| a + b).collect();
    let (x, a, b) = (reading(t, &all, q, &mut w, &mut u), reading(t, &z.told[0], q, &mut w, &mut u), reading(t, &z.told[1], q, &mut w, &mut u));
    let (c, d) = (crosswise(t, &z.told[0], &z.told[1], q), crosswise(t, &z.told[1], &z.told[0], q));
    let mut out = [[0.0; 2]; 3];
    for p in 0..2 {
        let m = z.mass[p];
        out[0][p] = x[p] / (m[0] + m[1]);
        out[1][p] = (a[p] / m[0] + b[p] / m[1]) / 2.0;
        out[2][p] = (c[p] / m[1] + d[p] / m[0]) / 2.0;
    }
    out
}

fn full(t: &Tree, looks: &[f64]) {
    // Half prediction, as the lab: pdcfr+/guess:cur:1:0.5 (alpha 2.3, gamma 5). avg: each player's own plays, as the lab adds them up. met: the plays as the other player met them
    let (n, s) = (t.kind.len(), t.slots);
    let (mut r, mut m, mut avg, mut met, mut told) = (vec![0.0; s], vec![0.0; s], vec![0.0; s], vec![0.0; s], vec![0.0; s]);
    let (mut reach, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    let mut own = vec![0.0; s];
    let share = |r: &[f64], m: &[f64], me: usize, out: &mut Vec<f64>| for i in 0..t.owner.len() { if t.owner[i] as usize == me {
        let all = t.at[i]..t.at[i + 1];
        let mut sum = 0.0;
        for a in all.clone() { out[a] = (r[a] + 0.5 * m[a]).max(0.0); sum += out[a]; }
        for a in all.clone() { out[a] = if sum > 0.0 { out[a] / sum } else { 1.0 / all.len() as f64 }; }
    } };
    // a plan's chances at every place, added to sums with a weight
    let add = |play: &[f64], me: usize, w: f64, own: &mut Vec<f64>, to: &mut Vec<f64>| for &i in &t.order { if t.owner[i] as usize == me { let x = if t.above[i] == NONE { 1.0 } else { own[t.above[i] as usize] }; for a in t.at[i]..t.at[i + 1] { own[a] = x * play[a]; to[a] += w * own[a]; } } };
    let mut play = vec![0.0; s];
    let mut mass = 0.0;
    let last = *looks.last().unwrap() as u64;
    let (mut w1, mut w2) = (vec![], vec![]);
    let mut sec = [0.0f64; 5];                                              // passes, the extra sums, one reading of the average, of the last play, one exact scoring
    let mut value = [0.0; 2];
    for pass in 1..=last {
        let c = ((pass - 1) as f64).powf(2.3);
        let clock = Instant::now();
        if pass > 1 { for x in r.iter_mut() { *x *= c / (c + 1.0); } }
        for me in 0..2 { share(&r, &m, me, &mut play); }
        let weight = (pass as f64).powi(5);
        let mut lasting = [[0.0; 2]; 2];
        for me in 0..2 {
            let aside = Instant::now();                                       // the lab's own average is kept for the comparison only
            add(&play, me, weight, &mut own, &mut avg);
            sec[0] -= aside.elapsed().as_secs_f64();
            reach[0] = 1.0;
            for h in 0..n {
                let (k, f, x) = (t.kind[h], t.first[h] as usize, reach[h]);
                if k == 0 { v[h] = t.value[h]; continue; }
                let p = if k == 1 { &t.prob[f..] } else { &play[t.at[t.info[h] as usize]..] };
                if k as usize == 2 + me { for a in 0..t.edges[h] as usize { reach[t.child[f + a] as usize] = x; } } else { for a in 0..t.edges[h] as usize { reach[t.child[f + a] as usize] = x * p[a]; } }
            }
            for i in 0..t.owner.len() { if t.owner[i] as usize == me { for a in t.at[i]..t.at[i + 1] { m[a] = 0.0; } } }
            for h in (0..n).rev() {
                let (k, f, e) = (t.kind[h], t.first[h] as usize, t.edges[h] as usize);
                if k == 0 { continue; }
                let at = if k == 1 { 0 } else { t.at[t.info[h] as usize] };
                let p = if k == 1 { &t.prob[f..f + e] } else { &play[at..at + e] };
                let mean: f64 = (0..e).map(|a| p[a] * v[t.child[f + a] as usize]).sum();
                v[h] = mean;
                if k as usize == 2 + me && reach[h] > 0.0 { let x = if me == 0 { reach[h] } else { -reach[h] }; for a in 0..e { m[at + a] += x * (v[t.child[f + a] as usize] - mean); } }
            }
            value[me] = v[0];
            for i in 0..t.owner.len() { if t.owner[i] as usize == me { for a in t.at[i]..t.at[i + 1] { r[a] = (r[a] + m[a]).max(0.0); } } }
            if me == 0 { add(&play, 1, weight, &mut own, &mut met); share(&r, &m, 0, &mut play); add(&play, 0, weight, &mut own, &mut met); }
        }
        sec[0] += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        for a in 0..s { told[a] += weight * m[a]; }
        sec[1] += clock.elapsed().as_secs_f64();
        mass += weight;
        if !looks.contains(&(pass as f64)) { continue; }
        let (q, qm) = (average(t, &avg), average(t, &met));
        let clock = Instant::now();
        let x = reading(t, &told, &qm, &mut w1, &mut w2);
        sec[2] = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        lasting[0] = reading(t, &m, &play, &mut w1, &mut w2);                 // play: player 1's after its update, player 2's as player 1 met it. m: both players' regrets of this pass
        sec[3] = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let y = exact(t, &q);
        sec[4] = clock.elapsed().as_secs_f64();
        let (z, l) = (exact(t, &qm), exact(t, &play));
        // player 1's regrets of the pass are measured from its old play: reading() takes off what the new play has in them, and that is just the change of the game's value
        println!("full {} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {} {} {:.9} {:.9} {:.9} {:.9} {:.9}", pass, y[0] + y[1], z[0] + z[1], (x[0] + x[1]) / mass, l[0] + l[1], lasting[0][0] + lasting[0][1], n, s, sec[0] / pass as f64, sec[1] / pass as f64, sec[2], sec[3], sec[4]);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = load(&a[1]);
    let by_steps = a[3].starts_with('t');
    let looks: Vec<f64> = a[3].trim_start_matches('t').split(',').map(|x| x.parse().unwrap()).collect();
    if a[2] == "full" { return full(&t, &looks); }
    let (seed, runs): (u64, u64) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let quick = a.len() > 6 && a[6] == "quick";
    for name in a[2].split(',') {
        let c = arm(name);
        for s in seed..seed + runs {
            let mut z = Run::new(&t, c, s, None);
            let mut spent = 0.0;
            for &look in &looks {
                let clock = Instant::now();
                if by_steps { while (z.steps as f64) < look { z.hold(); } } else { while (z.nodes as f64) < look * t.kind.len() as f64 || z.steps % (8 * c.hold) != 0 { z.hold(); } }
                spent += clock.elapsed().as_secs_f64();
                let q = average(&t, &z.avg);
                let clock = Instant::now();
                let x = exact(&t, &q);
                let score = clock.elapsed().as_secs_f64();
                let (g1, g2) = (x[0] - x[2], x[1] + x[2]);
                let clock = Instant::now();
                let all: Vec<f64> = z.told[0].iter().zip(&z.told[1]).map(|(a, b)| a + b).collect();
                let one = reading(&t, &all, &q, &mut vec![], &mut vec![]);
                let sec_read = clock.elapsed().as_secs_f64();
                let rd = if z.mass[0][1] > 0.0 { read(&t, &z, &q) } else { [[one[0] / z.mass[0][0], one[1] / z.mass[1][0].max(1e-300)], [f64::NAN; 2], [f64::NAN; 2]] };
                let (mut size, mut bound) = (0.0, 0.0);
                for i in 0..t.owner.len() { size += z.r[t.at[i]..t.at[i + 1]].iter().map(|v| v.max(0.0)).sum::<f64>(); bound += all[t.at[i]..t.at[i + 1]].iter().copied().fold(0.0, f64::max) / (z.mass[t.owner[i] as usize][0] + z.mass[t.owner[i] as usize][1]); }
                size /= z.steps as f64 / 2.0;
                let met = z.met.iter().filter(|x| **x).count();
                print!("{} {} {} {} {} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.6e} {:.6e} {} {}", name, s, look, z.steps, z.nodes, g1, g2, rd[0][0], rd[0][1], rd[1][0], rd[1][1], rd[2][0], rd[2][1], size, bound, met, z.met.len());
                let (b, v) = (top(&t, &all), |p: usize| (z.worth[p][0] + z.worth[p][1]) / (z.mass[p][0] + z.mass[p][1]));
                print!(" {:.8e} {:.8e}", b[0] / (z.mass[0][0] + z.mass[0][1]) + v(0), b[1] / (z.mass[1][0] + z.mass[1][1]) - v(1));
                if quick { println!(" nan nan nan nan 0 {:.6} {:.6} {:.6} 0", spent, sec_read, score); continue; }
                let clock = Instant::now();
                let mut b = Run::new(&t, Arm { draw: if c.draw == Draw::Alone { Draw::Alone } else { Draw::Even }, base: true, hold: 10, tick: 1000, plain: true, two: true, bare: false }, s + 250, Some(&q));
                while b.nodes < z.nodes || b.steps % 80 != 0 { b.hold(); }
                let f = read(&t, &b, &q);
                println!(" {:.8e} {:.8e} {:.8e} {:.8e} {} {:.6} {:.6} {:.6} {:.6}", f[0][0], f[0][1], f[2][0], f[2][1], b.nodes, spent, sec_read, score, clock.elapsed().as_secs_f64());
            }
        }
    }
}
