// Topic T53: sampled CFR on a tree in which one player gets a signal, with the choice how far the signal is trusted. Plan and result: topics/theory/side-2/T53.md (docs repository).
//   rustc --edition 2021 -O experiments/th53_sampler.rs -o F:/claude-hdd-scratch/theory/T53/bin/sampler.exe
//   sampler TREE MAP CALL ARMS LOOKS SEED RUNS        CALL: plain or today. LOOKS: traversals a player, or n:N for "the first look at N nodes or later", as the lab's runner looks
// MAP: 32-bit numbers, for each place its joint place, then for each node its twin (the same node under the first signal). th53_games.py writes it.
// Arms: apart (own sums, as the lab's program runs the tree), apart+twins (baselines shared by the twins), apart+borrow (a node without a baseline of its own borrows the last of its twins'), joined (one sum for all signals, baselines shared), joined+own (each node its own baselines, as the lab runs the merged tree),
//       lean:LUCK:C:GUARD:AVERAGE:BASE:CUT:SEEN  LUCK halves or visits, C how clear the usefulness must be, GUARD 0 for none, AVERAGE own or lean, BASE own, twins or borrow (its own, but a node without one of its own borrows the last of its twins'), CUT inf for none, SEEN all or late (visits seen before the last doubling count half, those before that a quarter ...)
// "today" is dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10, "plain" is cfr --est es --batch 1. Draws are made in the lab's order from the lab's generator, so apart gives the lab's numbers to the last digits.
// A line for each arm, run and look: arm, seed, traversals a player, nodes, what a best answer wins for player 1 against player 2's average, the same for player 2, mean weight on the own sums.
use std::fs;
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
fn matched(r: &[f64], out: &mut [f64]) {
    let mut s = 0.0;
    for (o, &x) in out.iter_mut().zip(r) { *o = x.max(0.0); s += *o; }
    for o in out.iter_mut() { *o = if s > 0.0 { *o / s } else { 1.0 / r.len() as f64 }; }
}

struct Tree { kind: Vec<u8>, first: Vec<u32>, edges: Vec<u32>, info: Vec<u32>, value: Vec<f64>, child: Vec<u32>, prob: Vec<f64>, owner: Vec<u8>, at: Vec<usize>, count: Vec<usize>, slots: usize,
    joint: Vec<usize>, twin: Vec<u32>, jat: Vec<usize>, jslots: usize, copies: Vec<usize>, above: Vec<u32>, last: Vec<[u32; 2]>, order: Vec<usize>, members: Vec<Vec<usize>> }
fn load(path: &str, map: &str) -> Tree {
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
    let (joint, twin) = if map == "-" { ((0..m).collect(), (0..n as u32).collect()) } else {
        let b = fs::read(map).unwrap();
        assert!(b.len() == 4 * (n + m));
        let v: Vec<u32> = b.chunks(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
        (v[..m].iter().map(|&x| x as usize).collect::<Vec<_>>(), v[m..].to_vec())
    };
    let groups = joint.iter().max().unwrap() + 1;
    let (mut size, mut copies) = (vec![0; groups], vec![0; groups]);
    for i in 0..m { assert!(copies[joint[i]] == 0 || size[joint[i]] == count[i]); size[joint[i]] = count[i]; copies[joint[i]] += 1; }
    let mut members = vec![vec![]; groups];
    for i in 0..m { members[joint[i]].push(i); }
    let mut jat = vec![0; groups + 1];
    for j in 0..groups { jat[j + 1] = jat[j] + size[j]; }
    Tree { kind, first, edges, info, value, child, prob, owner, slots: at[m], at, count, jslots: jat[groups], joint, twin, jat, copies, above, last, order, members }
}

#[derive(Clone, Copy, PartialEq)]
enum Play { Apart, Joined, Lean }
struct Arm { play: Play, twins: bool, borrow: bool, halves: bool, clear: f64, guard: f64, own_average: bool, cut: f64, forget: bool, blind: bool }
fn arm(text: &str) -> Arm {
    let p: Vec<&str> = text.split(':').collect();
    let a = Arm { play: Play::Apart, twins: false, borrow: false, halves: false, clear: 1.0, guard: 0.0, own_average: true, cut: f64::INFINITY, forget: false, blind: false };
    match p[0] {
        "apart" => a,
        "apart+twins" => Arm { twins: true, ..a },
        "apart+borrow" => Arm { borrow: true, ..a },
        "joined" => Arm { play: Play::Joined, twins: true, ..a },
        "joined+own" => Arm { play: Play::Joined, ..a },
        "lean" => Arm { play: Play::Lean, twins: p[5] == "twins", borrow: match p[5] { "own" | "twins" => false, "borrow" => true, _ => panic!() }, cut: p[6].parse().unwrap(), forget: match p[7] { "all" => false, "late" => true, _ => panic!() }, halves: match p[1] { "halves" => true, "visits" | "none" => false, _ => panic!() }, blind: p[1] == "none", clear: p[2].parse().unwrap(), guard: p[3].parse().unwrap(), own_average: match p[4] { "own" => true, "lean" => false, _ => panic!() } },
        _ => panic!("{}", text),
    }
}

struct Sums { r: Vec<f64>, clock: Vec<u32> }                    // regrets with the clock of the last discount
struct Run<'a> {
    t: &'a Tree, a: &'a Arm, today: bool, rng: Rng, point: Vec<u64>, base: Vec<f64>, lent: Vec<f64>,
    own: Sums, all: Sums, avg: Vec<f64>, held: Vec<f64>, touched: Vec<u32>, mark: Vec<bool>,
    logs: [Vec<f64>; 2], now: u32, half: usize, nodes: u64, weight: f64,
    // what was seen of the leads. Of a place: sum of the leads in each half, visits in each half, squares of its regrets. Of a joint place: see `see`
    lead: [Vec<f64>; 2], new: Vec<f64>, newn: Vec<f64>, newq: Vec<f64>, n: [Vec<f64>; 2], square: Vec<f64>, jn: Vec<f64>, seen: Vec<[f64; 6]>, mid: [Vec<f64>; 3], useful: Vec<f64>, luck: Vec<f64>, visits: Vec<f64>, next: Vec<f64>,
    told: [f64; 2],
}
impl<'a> Run<'a> {
    fn new(t: &'a Tree, a: &'a Arm, today: bool, seed: u64, logs: [Vec<f64>; 2]) -> Run<'a> {
        let (n, m, g) = (t.kind.len(), t.owner.len(), t.copies.len());
        let mut point = vec![0; if today { 2 * n } else { 0 }];
        if today {                                               // first points of the even draws: chance's nodes, then the players', for player 1's traversals and then for player 2's
            let mut z = Rng::new(seed ^ 0x6576_656e_6472_6177);
            for chance in [true, false] { for i in 0..2 * n { let k = t.kind[i % n]; if k > 0 && (k == 1) == chance { point[i] = z.next(); } } }
        }
        let zeros = |k: usize| vec![0.0; k];
        Run { t, a, today, rng: Rng::new(seed), point, base: if today { vec![if a.borrow { f64::NAN } else { 0.0 }; t.child.len()] } else { vec![] }, lent: zeros(if a.borrow && today { t.child.len() } else { 0 }), own: Sums { r: zeros(t.slots), clock: vec![0; m] }, all: Sums { r: zeros(t.jslots), clock: vec![0; g] },
            avg: zeros(t.slots), held: zeros(t.slots), touched: vec![], mark: vec![false; m], logs, now: 1, half: 0, nodes: 0, weight: 1.0,
            lead: [zeros(t.slots), zeros(t.slots)], new: zeros(t.slots), newn: zeros(m), newq: zeros(m), n: [zeros(m), zeros(m)], square: zeros(m), jn: zeros(g), seen: vec![[0.0; 6]; g],
            mid: [zeros(t.jslots), zeros(t.jslots), zeros(t.jslots)], useful: zeros(g), luck: zeros(g), visits: zeros(m), next: vec![2.0; g], told: [0.0; 2] }
    }
    fn discount(sums: &mut Sums, logs: &[Vec<f64>; 2], i: usize, from: usize, to: usize, now: u32) {
        let last = sums.clock[i];
        if last == now { return; }
        sums.clock[i] = now;
        if last == 0 { return; }
        let f = |l: &Vec<f64>| (l[now as usize] - l[last as usize]).exp();
        let (p, q) = (f(&logs[0]), f(&logs[1]));
        for r in &mut sums.r[from..to] { *r *= if *r > 0.0 { p } else { q }; }
    }
    // how far place i trusts its own sums
    fn trust(&self, i: usize) -> f64 {
        let (t, j) = (self.t, self.t.joint[i]);
        let n = self.n[0][i] + self.n[1][i];
        if self.a.guard > 0.0 {
            let plus: f64 = self.own.r[t.at[i]..t.at[i + 1]].iter().map(|x| x.max(0.0).powi(2)).sum();
            if plus > self.a.guard * self.a.guard * self.square[i] { return 1.0; }
        }
        let x = if self.a.blind { 0.0 } else { n * self.useful[j] };
        if x <= 0.0 { 0.0 } else if x >= self.a.cut * self.luck[j] { 1.0 } else { x / (x + self.luck[j]) }
    }
    fn strategy(&mut self, i: usize, out: &mut [f64]) {
        let t = self.t;
        let (j, at, e) = (t.joint[i], t.at[i], t.count[i]);
        let alone = t.copies[j] == 1;
        if self.today && (self.a.play != Play::Joined || alone) { Self::discount(&mut self.own, &self.logs, i, at, at + e, self.now); }
        if self.a.play == Play::Apart || alone { return matched(&self.own.r[at..at + e], out); }
        let jat = t.jat[j];
        if self.today { Self::discount(&mut self.all, &self.logs, j, jat, jat + e, self.now); }
        if self.a.play == Play::Joined { return matched(&self.all.r[jat..jat + e], out); }
        let w = self.trust(i);
        self.told[0] += w; self.told[1] += 1.0;
        if w >= 1.0 { return matched(&self.own.r[at..at + e], out); }
        let (own, all) = (if w > 0.0 { w / self.visits[i] } else { 0.0 }, (1.0 - w) / self.jn[j].max(1.0));
        let mut x = [0.0f64; 32];
        for a in 0..e { x[a] = all * self.all.r[jat + a] + own * self.own.r[at + a]; }
        matched(&x[..e], out)
    }
    fn number(&mut self, h: usize, me: usize) -> f64 {
        if !self.today { return unit(self.rng.next()); }
        let k = h + me * self.t.kind.len();
        let x = self.point[k];
        self.point[k] = x.wrapping_add(STEP);
        unit(x)
    }
    // an edge's baseline. b: its own place in the table, l: its twin's
    fn known(&self, b: usize, l: usize) -> f64 { let x = self.base[b]; if self.a.borrow && x.is_nan() { self.lent[l] } else { x } }
    fn learn(&mut self, b: usize, l: usize, v: f64) -> f64 { let x = self.known(b, l); self.base[b] = v; if self.a.borrow { self.lent[l] = v; } x }
    // value for player 1 of what was sampled below h on a traversal of player me
    fn go(&mut self, h: usize, me: usize) -> f64 {
        let t = self.t;
        self.nodes += 1;
        let (k, e, f) = (t.kind[h], t.edges[h] as usize, t.first[h] as usize);
        if k == 0 { return t.value[h]; }
        let b = if self.today && self.a.twins { t.first[t.twin[h] as usize] as usize } else { f };       // where its baselines are
        let l = if self.today && self.a.borrow { t.first[t.twin[h] as usize] as usize } else { 0 };
        if k == 1 {
            let x = self.number(h, me);
            let c = pick(x, &t.prob[f..f + e]);
            let v = self.go(t.child[f + c] as usize, me);
            if !self.today { return v; }
            let mean: f64 = (0..e).map(|a| t.prob[f + a] * self.known(b + a, l + a)).sum();
            return mean + v - self.learn(b + c, l + c, v);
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
            let mean: f64 = (0..e).map(|a| s[a] * self.known(b + a, l + a)).sum();
            return mean + v - self.learn(b + c, l + c, v);
        }
        let mut v = [0.0f64; 32];
        for a in 0..e { v[a] = self.go(t.child[f + a] as usize, me); if self.today { self.learn(b + a, l + a, v[a]); } }
        let mean: f64 = (0..e).map(|a| s[a] * v[a]).sum();
        let sign = if me == 0 { 1.0 } else { -1.0 };
        if !self.mark[i] { self.mark[i] = true; self.touched.push(i as u32); }
        for a in 0..e { self.held[at + a] += sign * (v[a] - mean); }
        if self.a.play == Play::Lean && t.copies[t.joint[i]] > 1 {
            let middle: f64 = v[..e].iter().sum::<f64>() / e as f64;
            for a in 0..e { self.new[at + a] += sign * (v[a] - middle); self.newq[i] += (v[a] - middle).powi(2); }
            self.newn[i] += 1.0;
        }
        mean
    }
    // after a hold: the regrets and leads its traversals found go into the sums
    fn flush(&mut self) {
        let t = self.t;
        while let Some(i) = self.touched.pop() {
            let i = i as usize;
            self.mark[i] = false;
            let (j, at, e) = (t.joint[i], t.at[i], t.count[i]);
            let group = t.copies[j] > 1;
            if group && self.a.play == Play::Lean { self.see(i); }
            for a in 0..e {
                let r = std::mem::take(&mut self.held[at + a]);
                self.own.r[at + a] += r;
                self.square[i] += r * r;
                if group && self.a.play != Play::Apart { self.all.r[t.jat[j] + a] += r; }
            }
        }
    }
    // Takes the new leads of place i into what is known of its joint place. With halves, over the places c of the joint place that were seen in both halves (m, m' the mean leads of a half, n the visits, h = 1 / (1 / n1 + 1 / n2)):
    //   seen = [sum n, sum n^2, sum n m.m', sum h, sum h |m - m'|^2, how many],  mid = [sum n m, sum n m', sum h (m - m')]
    // luck of one visit = (sum h |m - m'|^2 - |sum h (m - m')|^2 / sum h) / (how many - 1),  usefulness = (sum n m.m' - (sum n m).(sum n m') / sum n - (C - 1) (how many - 1) luck) / (sum n - sum n^2 / sum n)
    // With visits: seen = [sum n, sum n^2, sum n |m|^2, -, sum of all squares, how many], mid[0] = sum n m, and luck is the scatter of single visits about their place's mean
    fn see(&mut self, i: usize) {
        let t = self.t;
        let (j, at, e) = (t.joint[i], t.at[i], t.count[i]);
        let jat = t.jat[j];
        let new = std::mem::take(&mut self.newn[i]);
        let q = std::mem::take(&mut self.newq[i]);
        self.jn[j] += new;
        self.visits[i] += new;
        if self.a.forget && self.jn[j] >= self.next[j] { self.next[j] = 2.0 * self.jn[j]; self.fade(j); }
        if self.a.halves {
            self.told_halves(i, -1.0);
            self.n[self.half][i] += new;
            for a in at..at + e { self.lead[self.half][a] += std::mem::take(&mut self.new[a]); }
            self.told_halves(i, 1.0);
            let s = self.seen[j];
            self.useful[j] = 0.0;
            if s[5] < 2.0 { return; }
            let (mut cross, mut common) = (0.0, 0.0);
            for a in jat..jat + e { cross += self.mid[0][a] * self.mid[1][a]; common += self.mid[2][a].powi(2); }
            self.luck[j] = ((s[4] - common / s[3]) / (s[5] - 1.0)).max(0.0);
            self.useful[j] = ((s[2] - cross / s[0] - (self.a.clear - 1.0) * (s[5] - 1.0) * self.luck[j]) / (s[0] - s[1] / s[0]).max(1e-300)).max(0.0);
        } else {
            let (old, s) = (self.n[0][i], &mut self.seen[j]);
            let was: f64 = self.lead[0][at..at + e].iter().map(|x| x * x).sum();
            for a in 0..e { let x = std::mem::take(&mut self.new[at + a]); self.lead[0][at + a] += x; self.mid[0][jat + a] += x; }
            let is: f64 = self.lead[0][at..at + e].iter().map(|x| x * x).sum();
            let n = old + new;
            self.n[0][i] = n;
            s[0] += new; s[1] += n * n - old * old; s[2] += is / n - if old > 0.0 { was / old } else { 0.0 }; s[4] += q; if old == 0.0 { s[5] += 1.0; }
            let s = self.seen[j];
            self.useful[j] = 0.0;
            if s[5] < 2.0 || s[0] <= s[5] { return; }
            let middle: f64 = self.mid[0][jat..jat + e].iter().map(|x| x * x).sum::<f64>() / s[0];
            self.luck[j] = ((s[4] - s[2]) / (s[0] - s[5])).max(0.0);
            self.useful[j] = ((s[2] - middle - self.a.clear * (s[5] - 1.0) * self.luck[j]) / (s[0] - s[1] / s[0]).max(1e-300)).max(0.0);
        }
    }
    // what was seen so far counts half from now on
    fn fade(&mut self, j: usize) {
        let t = self.t;
        for &i in &t.members[j] { self.square[i] *= 0.5; for z in 0..2 { self.n[z][i] *= 0.5; for a in t.at[i]..t.at[i + 1] { self.lead[z][a] *= 0.5; } } }
        for a in t.jat[j]..t.jat[j + 1] { for z in 0..3 { self.mid[z][a] *= 0.5; } }
        for (x, f) in self.seen[j].iter_mut().zip([0.5, 0.25, 0.5, 0.5, 0.5, 1.0]) { *x *= f; }
    }
    fn told_halves(&mut self, i: usize, sign: f64) {
        let (x, y) = (self.n[0][i], self.n[1][i]);
        if x == 0.0 || y == 0.0 { return; }
        let (j, at, e) = (self.t.joint[i], self.t.at[i], self.t.count[i]);
        let jat = self.t.jat[j];
        let (n, h) = (x + y, 1.0 / (1.0 / x + 1.0 / y));
        let (mut cross, mut apart) = (0.0, 0.0);
        for a in 0..e {
            let (p, q) = (self.lead[0][at + a] / x, self.lead[1][at + a] / y);
            cross += p * q; apart += (p - q).powi(2);
            self.mid[0][jat + a] += sign * n * p; self.mid[1][jat + a] += sign * n * q; self.mid[2][jat + a] += sign * h * (p - q);
        }
        let s = &mut self.seen[j];
        for (z, d) in s.iter_mut().zip([n, n * n, n * cross, h, h * apart, 1.0]) { *z += sign * d; }
    }
    fn average(&self) -> Vec<f64> {
        let t = self.t;
        let mut all = vec![0.0; t.jslots];
        for i in 0..t.owner.len() { for a in 0..t.count[i] { all[t.jat[t.joint[i]] + a] += self.avg[t.at[i] + a]; } }
        let mut out = vec![0.0; t.slots];
        for i in 0..t.owner.len() {
            let (at, e, jat) = (t.at[i], t.count[i], t.jat[t.joint[i]]);
            let (own, joint): (f64, f64) = (self.avg[at..at + e].iter().sum(), all[jat..jat + e].iter().sum());
            let w = if t.copies[t.joint[i]] == 1 || self.a.play == Play::Apart || self.a.play == Play::Lean && self.a.own_average { 1.0 } else if self.a.play == Play::Joined { 0.0 } else { self.trust(i) };
            let w = if own <= 0.0 && self.a.play == Play::Lean { 0.0 } else { w };                                          // a place never met plays what the others of its kind play
            for a in 0..e {
                out[at + a] = if w * own <= 0.0 && (1.0 - w) * joint <= 0.0 { 1.0 / e as f64 }
                    else { (if w > 0.0 { w * self.avg[at + a] / own } else { 0.0 }) + if w < 1.0 { (1.0 - w) * all[jat + a] / joint } else { 0.0 } };
            }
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
    let t = load(&a[1], &a[2]);
    let today = match &a[3][..] { "today" => true, "plain" => false, _ => panic!() };
    let (by_nodes, looks) = match a[5].strip_prefix("n:") { Some(x) => (true, x), None => (false, &a[5][..]) };
    let looks: Vec<u64> = looks.split(',').map(|x| x.parse().unwrap()).collect();
    let (seed, runs): (u64, u64) = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let (hold, batch) = if today { (10, 1000) } else { (1, u64::MAX) };
    let clocks = if by_nodes { looks[looks.len() - 1] / 2000 } else { looks[looks.len() - 1] / 1000 } as usize + 3;
    let log = |e: f64| { let mut l = vec![0.0; clocks.min(2_000_000)]; for k in 2..l.len() { l[k] = l[k - 1] - ((k - 1) as f64).powf(-e).ln_1p(); } l };       // l[t]: sum of ln(s^e / (s^e + 1)) over s < t
    let logs = if today { [log(2.0), log(0.5)] } else { [vec![], vec![]] };
    for name in a[4].split(',') {
        let arm = arm(name);
        for s in seed..seed + runs {
            let mut z = Run::new(&t, &arm, today, s, logs.clone());
            let (mut steps, mut l) = (0u64, 0);
            while l < looks.len() {
                let me = (steps / hold % 2) as usize;
                if today { z.now = (steps / (2 * batch)) as u32 + 1; z.weight = z.now as f64; }
                z.half = (steps / (2 * hold) % 2) as usize;
                z.go(0, me);
                steps += 1;
                if steps % hold == 0 { z.flush(); }
                while l < looks.len() && if by_nodes { z.nodes >= looks[l] } else { steps == 2 * looks[l] } {
                    let p = z.average();
                    println!("{} {} {} {} {:.12e} {:.12e} {:.4}", name, s, steps as f64 / 2.0, z.nodes, best(&t, &p, 0), best(&t, &p, 1), z.told[0] / z.told[1].max(1.0));
                    z.told = [0.0; 2];
                    l += 1;
                }
            }
        }
    }
}
