// Follow-up F5 of side batch 2: sampled CFR with and without a pull, on any tree of the lab. A cut-down copy of th53_sampler.rs. Page: topics/theory/side-2/F5.md (docs repository).
//   rustc --edition 2021 -O experiments/th5f_sampler.rs -o F:/claude-hdd-scratch/theory/F5/bin/sampler.exe
//   sampler TREE CALL ARMS LOOKS SEED RUNS        CALL: plain or today. LOOKS: numbers of nodes. A look is taken after the traversal that reaches it, as in the lab's runner
// "today" is dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10, "plain" is cfr --est es --batch 1. Draws are made in the lab's order from the lab's generator, so the arm `none` gives the lab's numbers.
// Arms:
//   none                    the call as it is
//   floor                   the regret sums are cut at 0 after each hold (a control)
//   pull:C:CLOCK:FLOOR:G    plays the positive parts of R + G D. R: the call's own sums, untouched (FLOOR 1: cut at 0 after each hold). D: the recent regrets. After a hold that brought the regrets r,
//                           D <- m D + (1 - p) r with p = C / (t + 2 C) and m = ((s + 1.5 C + 0.5) / (t + 1.5 C + 0.5))^(2 C), s the time of the place's last regrets: the product of the (1 - p)^2 in between.
//                           So D holds about the last 1 / (2 C + 1) of the run. t: CLOCK run: the learner's holds so far, seen or not. CLOCK place: the holds that met this place.
//                           Without floors and discounts that is T54's pull but for terms with p^2 (T54-proofs.md, part 6).
// A line for each run, arm and look: arm, seed, nodes, what a best answer wins for player 1 against player 2's average, the same for player 2, seconds of the traversals so far.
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

struct Tree { kind: Vec<u8>, first: Vec<u32>, edges: Vec<u32>, info: Vec<u32>, value: Vec<f64>, child: Vec<u32>, prob: Vec<f64>, owner: Vec<u8>, at: Vec<usize>, count: Vec<usize>, slots: usize,
    above: Vec<u32>, last: Vec<[u32; 2]>, order: Vec<usize> }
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
    let mut last = vec![[NONE; 2]; n];                         // each player's last move (place and action) on the way to a node
    let mut above = vec![NONE; m];
    let mut depth = vec![0; m];
    for h in 0..n {
        let l = last[h];
        if kind[h] >= 2 { let i = info[h] as usize; above[i] = l[kind[h] as usize - 2]; }
        for a in 0..edges[h] { let c = child[(first[h] + a) as usize] as usize; last[c] = l; if kind[h] >= 2 { last[c][kind[h] as usize - 2] = at[info[h] as usize] as u32 + a; } }
    }
    let mut place = vec![0; at[m]];
    for i in 0..m { for s in at[i]..at[i + 1] { place[s] = i; } }
    for i in 0..m { let mut j = i; while above[j] != NONE { j = place[above[j] as usize]; depth[i] += 1; } }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| depth[i]);
    Tree { kind, first, edges, info, value, child, prob, owner, slots: at[m], at, count, above, last, order }
}

#[derive(Clone, Copy)]
struct Arm { pull: bool, c: f64, own_clock: bool, floor: bool, g: f64 }
fn arm(text: &str) -> Arm {
    let p: Vec<&str> = text.split(':').collect();
    let a = Arm { pull: false, c: 0.0, own_clock: false, floor: false, g: 0.0 };
    match p[0] {
        "none" => a,
        "floor" => Arm { floor: true, ..a },
        "pull" => Arm { pull: true, c: p[1].parse().unwrap(), own_clock: match p[2] { "run" => false, "place" => true, _ => panic!() }, floor: p[3] == "1", g: p[4].parse().unwrap() },
        _ => panic!("{}", text),
    }
}

struct Run<'a> {
    t: &'a Tree, a: Arm, today: bool, rng: Rng, point: Vec<u64>, base: Vec<f64>, r: Vec<f64>, clock: Vec<u32>, avg: Vec<f64>, held: Vec<f64>, touched: Vec<u32>, mark: Vec<bool>,
    logs: &'a [Vec<f64>; 2], now: u32, nodes: u64, weight: f64, d: Vec<f64>, seen: Vec<u32>, holds: [u32; 2],
}
impl<'a> Run<'a> {
    fn new(t: &'a Tree, a: Arm, today: bool, seed: u64, logs: &'a [Vec<f64>; 2]) -> Run<'a> {
        let (n, m) = (t.kind.len(), t.owner.len());
        let mut point = vec![0; if today { 2 * n } else { 0 }];
        if today {                                               // first points of the even draws: chance's nodes, then the players', for player 1's traversals and then for player 2's
            let mut z = Rng::new(seed ^ 0x6576_656e_6472_6177);
            for chance in [true, false] { for i in 0..2 * n { let k = t.kind[i % n]; if k > 0 && (k == 1) == chance { point[i] = z.next(); } } }
        }
        Run { t, a, today, rng: Rng::new(seed), point, base: vec![0.0; if today { t.child.len() } else { 0 }], r: vec![0.0; t.slots], clock: vec![0; m], avg: vec![0.0; t.slots], held: vec![0.0; t.slots], touched: vec![], mark: vec![false; m],
            logs, now: 1, nodes: 0, weight: 1.0, d: vec![0.0; if a.pull { t.slots } else { 0 }], seen: vec![0; m], holds: [0; 2] }
    }
    // what is left at time t of the recent regrets of time s
    fn left(&self, s: u32, t: u32) -> f64 {
        if s >= t { return 1.0; }
        let q = 1.5 * self.a.c + 0.5;
        ((s as f64 + q) / (t as f64 + q)).powi((2.0 * self.a.c) as i32)
    }
    fn strategy(&mut self, i: usize, out: &mut [f64]) {
        let (at, e) = (self.t.at[i], self.t.count[i]);
        if self.today && self.clock[i] != self.now {
            let last = self.clock[i] as usize;
            self.clock[i] = self.now;
            if last > 0 {
                let f = |l: &Vec<f64>| (l[self.now as usize] - l[last]).exp();
                let (p, q) = (f(&self.logs[0]), f(&self.logs[1]));
                for r in &mut self.r[at..at + e] { *r *= if *r > 0.0 { p } else { q }; }
            }
        }
        let mut sum = 0.0;
        if self.a.pull {
            let m = self.a.g * if self.a.own_clock { 1.0 } else { self.left(self.seen[i], self.holds[self.t.owner[i] as usize]) };
            for a in 0..e { out[a] = (self.r[at + a] + m * self.d[at + a]).max(0.0); sum += out[a]; }
        } else {
            for a in 0..e { out[a] = self.r[at + a].max(0.0); sum += out[a]; }
        }
        for o in out.iter_mut() { *o = if sum > 0.0 { *o / sum } else { 1.0 / e as f64 }; }
    }
    fn number(&mut self, h: usize, me: usize) -> f64 {
        if !self.today { return unit(self.rng.next()); }
        let k = h + me * self.t.kind.len();
        let x = self.point[k];
        self.point[k] = x.wrapping_add(STEP);
        unit(x)
    }
    // value for player 1 of what was sampled below h on a traversal of player me
    fn go(&mut self, h: usize, me: usize) -> f64 {
        let t = self.t;
        self.nodes += 1;
        let (k, e, f) = (t.kind[h], t.edges[h] as usize, t.first[h] as usize);
        if k == 0 { return t.value[h]; }
        if k == 1 {
            let x = self.number(h, me);
            let c = pick(x, &t.prob[f..f + e]);
            let v = self.go(t.child[f + c] as usize, me);
            if !self.today { return v; }
            let mean: f64 = (0..e).map(|a| t.prob[f + a] * self.base[f + a]).sum();
            return mean + v - std::mem::replace(&mut self.base[f + c], v);
        }
        let i = t.info[h] as usize;
        let at = t.at[i];
        let mut s = [0.0f64; 32];
        self.strategy(i, &mut s[..e]);
        if k as usize != 2 + me {
            for a in 0..e { self.avg[at + a] += self.weight * s[a]; }
            let x = self.number(h, me);
            let c = pick(x, &s[..e]);
            let v = self.go(t.child[f + c] as usize, me);
            if !self.today { return v; }
            let mean: f64 = (0..e).map(|a| s[a] * self.base[f + a]).sum();
            return mean + v - std::mem::replace(&mut self.base[f + c], v);
        }
        let mut v = [0.0f64; 32];
        for a in 0..e { v[a] = self.go(t.child[f + a] as usize, me); if self.today { self.base[f + a] = v[a]; } }
        let mean: f64 = (0..e).map(|a| s[a] * v[a]).sum();
        let sign = if me == 0 { 1.0 } else { -1.0 };
        if !self.mark[i] { self.mark[i] = true; self.touched.push(i as u32); }
        for a in 0..e { self.held[at + a] += sign * (v[a] - mean); }
        mean
    }
    // after a hold: the regrets its traversals found go into the sums
    fn flush(&mut self, me: usize) {
        self.holds[me] += 1;
        while let Some(i) = self.touched.pop() {
            let i = i as usize;
            self.mark[i] = false;
            let (at, e) = (self.t.at[i], self.t.count[i]);
            let (mut m, mut q) = (0.0, 0.0);
            if self.a.pull {
                let now = if self.a.own_clock { self.seen[i] + 1 } else { self.holds[me] };
                m = self.left(self.seen[i], now);
                q = 1.0 - self.a.c / (now as f64 + 2.0 * self.a.c);
                self.seen[i] = now;
            }
            for a in at..at + e {
                let r = std::mem::take(&mut self.held[a]);
                self.r[a] += r;
                if self.a.floor && self.r[a] < 0.0 { self.r[a] = 0.0; }
                if self.a.pull { self.d[a] = m * self.d[a] + q * r; }
            }
        }
    }
    fn average(&self) -> Vec<f64> {
        let t = self.t;
        let mut out = vec![0.0; t.slots];
        for i in 0..t.owner.len() {
            let sum: f64 = self.avg[t.at[i]..t.at[i + 1]].iter().sum();
            for a in t.at[i]..t.at[i + 1] { out[a] = if sum > 0.0 { self.avg[a] / sum } else { 1.0 / t.count[i] as f64 }; }
        }
        out
    }
}
// what a best answer of player me wins against the other's strategy
fn best(t: &Tree, s: &[f64], me: usize) -> f64 {
    let n = t.kind.len();
    let mut reach = vec![1.0f64; n];
    let mut worth = vec![0.0; t.slots];
    let mut start = 0.0;
    for h in 0..n {
        let (f, r) = (t.first[h] as usize, reach[h]);
        if t.kind[h] == 0 {
            let v = r * if me == 0 { t.value[h] } else { -t.value[h] };
            if t.last[h][me] == NONE { start += v; } else { worth[t.last[h][me] as usize] += v; }
        }
        for a in 0..t.edges[h] as usize { reach[t.child[f + a] as usize] = r * if t.kind[h] == 1 { t.prob[f + a] } else if t.kind[h] as usize == 2 + me { 1.0 } else { s[t.at[t.info[h] as usize] + a] }; }
    }
    for &i in t.order.iter().rev() {
        if t.owner[i] as usize != me { continue; }
        let v = worth[t.at[i]..t.at[i + 1]].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if t.above[i] == NONE { start += v; } else { worth[t.above[i] as usize] += v; }
    }
    start
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = load(&a[1]);
    let today = match &a[2][..] { "today" => true, "plain" => false, _ => panic!() };
    let looks: Vec<u64> = a[4].split(',').map(|x| x.parse().unwrap()).collect();
    let (seed, runs): (u64, u64) = (a[5].parse().unwrap(), a[6].parse().unwrap());
    let (hold, batch) = if today { (10, 1000) } else { (1, u64::MAX) };
    let clocks = (looks[looks.len() - 1] / 2000) as usize + 3;
    let log = |e: f64| { let mut l = vec![0.0; clocks]; for k in 2..l.len() { l[k] = l[k - 1] - ((k - 1) as f64).powf(-e).ln_1p(); } l };       // l[t]: sum of ln(s^e / (s^e + 1)) over s < t
    let logs = if today { [log(2.0), log(0.5)] } else { [vec![], vec![]] };
    let names: Vec<&str> = a[3].split(',').collect();
    for s in seed..seed + runs {
        for k in 0..names.len() {
            let name = names[(k + s as usize) % names.len()];          // another arm begins in each run, for the clock's sake
            let mut z = Run::new(&t, arm(name), today, s, &logs);
            let (mut steps, mut seconds) = (0u64, 0.0);
            for &look in &looks {
                let start = Instant::now();
                while z.nodes < look {
                    let me = (steps / hold % 2) as usize;
                    if today { z.now = (steps / (2 * batch)) as u32 + 1; z.weight = z.now as f64; }
                    z.go(0, me);
                    steps += 1;
                    if steps % hold == 0 { z.flush(me); }
                }
                seconds += start.elapsed().as_secs_f64();
                let p = z.average();
                println!("{} {} {} {:.12e} {:.12e} {:.6}", name, s, z.nodes, best(&t, &p, 0), best(&t, &p, 1), seconds);
            }
        }
    }
}
