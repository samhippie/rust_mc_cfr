// Standalone sampled MCCFR runner for Theory Batch 2 (T9).
// Supports 5 modes matching lab-edf5768.exe semantics:
//   cfr_es    : plain cfr (no floor, uniform avg), es
//   cfr_esb   : plain cfr (no floor, uniform avg), es+even:opp/predict
//   dcfr_esb  : dcfr:2:0.5:1 (alpha=2, beta=0.5, gamma=1, no floor), es+even:opp/predict
//   plus_es   : plus (floor at 0, linear avg t), es
//   cfr_os    : plain cfr (no floor, uniform avg), os:0.6
//
// Usage:
//   th09_sample.exe MODE TREE_BIN --clock <traversals|nodes> --budget N --runs R
//                   [--seed-base S] [--points K] [--first F] [--deltas 0.25,0.15,0.10]
//                   [--dump-seeds]
//
// Prints one JSON object to stdout.

use std::env;
use std::fs::File;
use std::io::Read;
use std::time::Instant;

const GOLDEN_STEP: u64 = 0x9e37_79b9_7f4a_7c15;
const EVEN_SEED_XOR: u64 = 0x6576_656e_6472_6177;

#[derive(Clone)]
struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    fn from_seed(seed: u64) -> FastRng {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        FastRng { s: [next(), next(), next(), next()] }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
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

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    #[inline(always)]
    fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    CfrEs,
    CfrEsb,
    DcfrEsb,
    PlusEs,
    CfrOs,
}

impl Mode {
    fn parse(s: &str) -> Mode {
        match s {
            "cfr_es" => Mode::CfrEs,
            "cfr_esb" => Mode::CfrEsb,
            "dcfr_esb" => Mode::DcfrEsb,
            "plus_es" => Mode::PlusEs,
            "cfr_os" => Mode::CfrOs,
            _ => panic!("Unknown mode: {}", s),
        }
    }
    fn has_floor(self) -> bool {
        matches!(self, Mode::PlusEs)
    }
    fn has_dcfr(self) -> bool {
        matches!(self, Mode::DcfrEsb)
    }
    fn has_baseline(self) -> bool {
        matches!(self, Mode::CfrEsb | Mode::DcfrEsb)
    }
    fn is_os(self) -> bool {
        matches!(self, Mode::CfrOs)
    }
    fn gamma(self) -> f64 {
        match self {
            Mode::PlusEs | Mode::DcfrEsb => 1.0,
            _ => 0.0,
        }
    }
}

struct Tree {
    num_nodes: usize,
    num_edges: usize,
    num_infosets: usize,
    total_actions: usize,
    event_root: usize,
    eps: f64,
    payoff_range: f64,
    kind: Vec<i32>,
    first: Vec<usize>,
    count: Vec<usize>,
    infoset: Vec<i32>,
    child: Vec<usize>,
    value: Vec<f64>,
    event_val: Vec<f64>,
    prob: Vec<f64>,
    owner: Vec<i32>,
    offset: Vec<usize>,
    info_count: Vec<usize>,
    info_nodes: Vec<Vec<usize>>,
    event_info_nodes: Vec<Vec<usize>>,
    node_depth: Vec<usize>,
    in_event: Vec<bool>,
    max_depth: usize,
    max_act: usize,
}

fn read_i32_vec(buf: &[u8], off: &mut usize, n: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let v = i32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        out.push(v);
    }
    out
}

fn read_f64_vec(buf: &[u8], off: &mut usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let v = f64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
        *off += 8;
        out.push(v);
    }
    out
}

impl Tree {
    fn load(path: &str) -> Tree {
        let mut f = File::open(path).expect("open TH09TREE");
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).expect("read TH09TREE");
        let mut off = 0;
        let hdr = read_i32_vec(&buf, &mut off, 8);
        let num_nodes = hdr[0] as usize;
        let num_edges = hdr[1] as usize;
        let num_infosets = hdr[2] as usize;
        let total_actions = hdr[3] as usize;
        let event_root = hdr[6] as usize;
        let fhdr = read_f64_vec(&buf, &mut off, 2);
        let eps = fhdr[0];
        let payoff_range = fhdr[1];

        let kind = read_i32_vec(&buf, &mut off, num_nodes);
        let first: Vec<usize> = read_i32_vec(&buf, &mut off, num_nodes).into_iter().map(|x| x as usize).collect();
        let count: Vec<usize> = read_i32_vec(&buf, &mut off, num_nodes).into_iter().map(|x| x as usize).collect();
        let infoset = read_i32_vec(&buf, &mut off, num_nodes);
        let child: Vec<usize> = read_i32_vec(&buf, &mut off, num_edges).into_iter().map(|x| x as usize).collect();
        let value = read_f64_vec(&buf, &mut off, num_nodes);
        let event_val = read_f64_vec(&buf, &mut off, num_nodes);
        let prob = read_f64_vec(&buf, &mut off, num_edges);
        let owner = read_i32_vec(&buf, &mut off, num_infosets);
        let offset: Vec<usize> = read_i32_vec(&buf, &mut off, num_infosets).into_iter().map(|x| x as usize).collect();
        let info_count: Vec<usize> = read_i32_vec(&buf, &mut off, num_infosets).into_iter().map(|x| x as usize).collect();

        let mut node_depth = vec![0usize; num_nodes];
        let mut stack = vec![0usize];
        let mut max_depth = 0usize;
        while let Some(u) = stack.pop() {
            if node_depth[u] > max_depth {
                max_depth = node_depth[u];
            }
            let f0 = first[u];
            let n0 = count[u];
            for e in f0..f0 + n0 {
                let c = child[e];
                node_depth[c] = node_depth[u] + 1;
                stack.push(c);
            }
        }
        let mut in_event = vec![false; num_nodes];
        let mut estack = vec![event_root];
        while let Some(u) = estack.pop() {
            if !in_event[u] {
                in_event[u] = true;
                let f0 = first[u];
                let n0 = count[u];
                for e in f0..f0 + n0 {
                    estack.push(child[e]);
                }
            }
        }
        let mut info_nodes = vec![Vec::new(); num_infosets];
        let mut event_info_nodes = vec![Vec::new(); num_infosets];
        for u in 0..num_nodes {
            let id = infoset[u];
            if id >= 0 {
                let i = id as usize;
                info_nodes[i].push(u);
                if in_event[u] {
                    event_info_nodes[i].push(u);
                }
            }
        }
        let max_act = *info_count.iter().max().unwrap_or(&2);
        Tree {
            num_nodes,
            num_edges,
            num_infosets,
            total_actions,
            event_root,
            eps,
            payoff_range,
            kind,
            first,
            count,
            infoset,
            child,
            value,
            event_val,
            prob,
            owner,
            offset,
            info_count,
            info_nodes,
            event_info_nodes,
            node_depth,
            in_event,
            max_depth,
            max_act,
        }
    }

    fn best_response(
        &self,
        p: i32,
        sigma: &[f64],
        event_only: bool,
        reach: &mut [f64],
        br: &mut [f64],
        aval: &mut [f64],
        done_info: &mut [bool],
    ) -> f64 {
        let sign = if p == 0 { 1.0 } else { -1.0 };
        let root = if event_only { self.event_root } else { 0 };
        let vals = if event_only { &self.event_val } else { &self.value };
        let start_node = root;
        reach[root] = 1.0;
        for u in start_node..self.num_nodes {
            if event_only && !self.in_event[u] {
                continue;
            }
            let k = self.kind[u];
            if k == 0 {
                br[u] = reach[u] * sign * vals[u];
                continue;
            }
            let f0 = self.first[u];
            let n0 = self.count[u];
            let r = reach[u];
            if k == 1 {
                for e in 0..n0 {
                    reach[self.child[f0 + e]] = r * self.prob[f0 + e];
                }
            } else if k == 2 + p {
                for e in 0..n0 {
                    reach[self.child[f0 + e]] = r;
                }
            } else {
                let off = self.offset[self.infoset[u] as usize];
                for e in 0..n0 {
                    reach[self.child[f0 + e]] = r * sigma[off + e];
                }
            }
        }
        for x in done_info.iter_mut() {
            *x = false;
        }
        let min_d = self.node_depth[root];
        for d in (min_d..=self.max_depth).rev() {
            for u in start_node..self.num_nodes {
                if self.node_depth[u] != d || (event_only && !self.in_event[u]) {
                    continue;
                }
                let k = self.kind[u];
                if k == 1 || (k >= 2 && k != 2 + p) {
                    let f0 = self.first[u];
                    let n0 = self.count[u];
                    let mut s = 0.0;
                    for e in 0..n0 {
                        s += br[self.child[f0 + e]];
                    }
                    br[u] = s;
                }
            }
            for u in start_node..self.num_nodes {
                if self.node_depth[u] != d || (event_only && !self.in_event[u]) {
                    continue;
                }
                if self.kind[u] == 2 + p {
                    let i = self.infoset[u] as usize;
                    if done_info[i] {
                        continue;
                    }
                    done_info[i] = true;
                    let nodes = if event_only { &self.event_info_nodes[i] } else { &self.info_nodes[i] };
                    let n0 = self.info_count[i];
                    for a in 0..n0 {
                        aval[a] = 0.0;
                    }
                    for &hu in nodes {
                        let f0 = self.first[hu];
                        for a in 0..n0 {
                            aval[a] += br[self.child[f0 + a]];
                        }
                    }
                    let mut best_a = 0usize;
                    let mut best_v = aval[0];
                    for a in 1..n0 {
                        if aval[a] > best_v {
                            best_v = aval[a];
                            best_a = a;
                        }
                    }
                    for &hu in nodes {
                        let f0 = self.first[hu];
                        br[hu] = br[self.child[f0 + best_a]];
                    }
                }
            }
        }
        br[root]
    }

    fn nash_conv(
        &self,
        sigma: &[f64],
        event_only: bool,
        reach: &mut [f64],
        br: &mut [f64],
        aval: &mut [f64],
        done_info: &mut [bool],
    ) -> f64 {
        let b0 = self.best_response(0, sigma, event_only, reach, br, aval, done_info);
        let b1 = self.best_response(1, sigma, event_only, reach, br, aval, done_info);
        b0 + b1
    }
}

// Cumulative log discount products for DCFR(alpha=2.0, beta=0.5)
struct DcfrTable {
    log_pos: Vec<f64>,
    log_neg: Vec<f64>,
}

impl DcfrTable {
    fn new() -> DcfrTable {
        DcfrTable { log_pos: vec![0.0, 0.0], log_neg: vec![0.0, 0.0] }
    }

    #[inline]
    fn ensure(&mut self, to: usize) {
        let mut cur = self.log_pos.len() - 1;
        if to <= cur {
            return;
        }
        self.log_pos.reserve(to - cur);
        self.log_neg.reserve(to - cur);
        while cur < to {
            let k = cur.max(1) as f64;
            let k2 = k * k;
            let dp = (k2 / (k2 + 1.0)).ln();
            let ks = k.sqrt();
            let dn = (ks / (ks + 1.0)).ln();
            let lp = self.log_pos[cur] + dp;
            let ln = self.log_neg[cur] + dn;
            self.log_pos.push(lp);
            self.log_neg.push(ln);
            cur += 1;
        }
    }

    #[inline]
    fn products(&mut self, from: usize, to: usize) -> (f64, f64) {
        let f = from.max(1);
        if to <= f {
            return (1.0, 1.0);
        }
        if to == f + 1 {
            let k = f as f64;
            let k2 = k * k;
            let ks = k.sqrt();
            return (k2 / (k2 + 1.0), ks / (ks + 1.0));
        }
        self.ensure(to);
        let lp = self.log_pos[to] - self.log_pos[f];
        let ln = self.log_neg[to] - self.log_neg[f];
        (if lp < -700.0 { 0.0 } else { lp.exp() }, if ln < -700.0 { 0.0 } else { ln.exp() })
    }
}

#[inline(always)]
fn pick_cdf(x: f64, probs: &[f64]) -> usize {
    let mut rem = x;
    let n = probs.len();
    let mut last = 0usize;
    for i in 0..n {
        let p = probs[i];
        if p > 0.0 {
            last = i;
            if rem < p {
                return i;
            }
            rem -= p;
        }
    }
    last
}

struct Solver<'a> {
    tree: &'a Tree,
    mode: Mode,
    rng: FastRng,
    points: Vec<u64>,
    stride: usize,
    regrets: Vec<f64>,
    sums: Vec<f64>,
    baseline: Vec<f64>,
    last_t: Vec<u64>,
    dcfr: DcfrTable,
    touches: u64,
    steps: u64,
    scratch: Vec<f64>,
    top: usize,
    os_eps: f64,
}

impl<'a> Solver<'a> {
    fn new(tree: &'a Tree, mode: Mode, seed: u64) -> Solver<'a> {
        let rng = FastRng::from_seed(seed);
        let mut points = Vec::new();
        let stride = tree.num_nodes;
        if mode.has_baseline() {
            // Matches solver.rs Points::new for Draws::Each { upto: Opponent, by_depth: false }
            let mut prng = FastRng::from_seed(seed ^ EVEN_SEED_XOR);
            points = vec![0u64; 2 * stride];
            for chance in [true, false] {
                for i in 0..2 * stride {
                    let k = tree.kind[i % stride];
                    let fill = if k == 1 { chance } else if k >= 2 { !chance } else { false };
                    if fill {
                        points[i] = prng.next_u64();
                    }
                }
            }
        }
        Solver {
            tree,
            mode,
            rng,
            points,
            stride,
            regrets: vec![0.0; tree.total_actions],
            sums: vec![0.0; tree.total_actions],
            baseline: vec![0.0; if mode.has_baseline() { tree.num_edges } else { 0 }],
            last_t: vec![0u64; if mode.has_dcfr() { tree.num_infosets } else { 0 }],
            dcfr: DcfrTable::new(),
            touches: 0,
            steps: 0,
            scratch: vec![0.0; 64 * (tree.max_depth + 4) * tree.max_act],
            top: 0,
            os_eps: 0.6,
        }
    }

    #[inline(always)]
    fn draw_point(&mut self, node: usize, player: i32) -> f64 {
        let idx = player as usize * self.stride + node;
        let pt = self.points[idx];
        self.points[idx] = pt.wrapping_add(GOLDEN_STEP);
        (pt >> 11) as f64 / (1u64 << 53) as f64
    }

    #[inline(always)]
    fn catch_up(&mut self, info: usize, t: u64) {
        if !self.mode.has_dcfr() {
            return;
        }
        let prev = self.last_t[info];
        if prev == t {
            return;
        }
        self.last_t[info] = t;
        if prev == 0 || t <= prev {
            return;
        }
        let (pos_d, neg_d) = self.dcfr.products(prev as usize, t as usize);
        let off = self.tree.offset[info];
        let n = self.tree.info_count[info];
        for a in 0..n {
            let v = self.regrets[off + a];
            self.regrets[off + a] = if v >= 0.0 { v * pos_d } else { v * neg_d };
        }
    }

    #[inline(always)]
    fn strategy_to_scratch(&mut self, info: usize, base: usize) {
        let off = self.tree.offset[info];
        let n = self.tree.info_count[info];
        let mut s = 0.0;
        for a in 0..n {
            let v = self.regrets[off + a];
            if v > 0.0 {
                self.scratch[base + a] = v;
                s += v;
            } else {
                self.scratch[base + a] = 0.0;
            }
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for a in 0..n {
                self.scratch[base + a] *= inv;
            }
        } else {
            let u = 1.0 / n as f64;
            for a in 0..n {
                self.scratch[base + a] = u;
            }
        }
    }

    #[inline(always)]
    fn add_regret(&mut self, slot: usize, val: f64) {
        let v = self.regrets[slot] + val;
        self.regrets[slot] = if self.mode.has_floor() && v < 0.0 { 0.0 } else { v };
    }

    #[inline(always)]
    fn weight(&self, t: u64) -> f64 {
        let g = self.mode.gamma();
        if g == 0.0 {
            1.0
        } else if g == 1.0 {
            t as f64
        } else {
            (t as f64).powf(g)
        }
    }

    fn walk_es_plain(&mut self, node: usize, player: i32, w: f64) -> f64 {
        self.touches += 1;
        let k = self.tree.kind[node];
        if k == 0 {
            return if player == 0 { self.tree.value[node] } else { -self.tree.value[node] };
        }
        let f0 = self.tree.first[node];
        let n0 = self.tree.count[node];
        if k == 1 {
            let x = self.rng.next_f64();
            let idx = pick_cdf(x, &self.tree.prob[f0..f0 + n0]);
            return self.walk_es_plain(self.tree.child[f0 + idx], player, w);
        }
        let info = self.tree.infoset[node] as usize;
        let off = self.tree.offset[info];
        let base = self.top;
        self.top = base + 2 * n0;
        self.strategy_to_scratch(info, base);
        let ret = if k == 2 + player {
            let mut v = 0.0;
            for a in 0..n0 {
                let child = self.tree.child[f0 + a];
                let wa = self.walk_es_plain(child, player, w);
                self.scratch[base + n0 + a] = wa;
                v += self.scratch[base + a] * wa;
            }
            for a in 0..n0 {
                let reg = self.scratch[base + n0 + a] - v;
                self.add_regret(off + a, reg);
            }
            v
        } else {
            for a in 0..n0 {
                self.sums[off + a] += w * self.scratch[base + a];
            }
            let x = self.rng.next_f64();
            let idx = pick_cdf(x, &self.scratch[base..base + n0]);
            let child = self.tree.child[f0 + idx];
            self.walk_es_plain(child, player, w)
        };
        self.top = base;
        ret
    }

    // Matches solver.rs walk() with Estimator::External, Draws::Each { upto: Opponent }, Baseline::Predictive
    // Values are P0's (sign applied when adding regrets), matching solver.rs verbatim.
    fn walk_es_predict(&mut self, node: usize, player: i32, t: u64, w: f64) -> (f64, f64) {
        self.touches += 1;
        let k = self.tree.kind[node];
        if k == 0 {
            let v = self.tree.value[node];
            return (v, v);
        }
        let f0 = self.tree.first[node];
        let n0 = self.tree.count[node];
        if k == 1 {
            let x = self.draw_point(node, player);
            let idx = pick_cdf(x, &self.tree.prob[f0..f0 + n0]);
            let child = self.tree.child[f0 + idx];
            let (v, vn) = self.walk_es_predict(child, player, t, w);
            let mut expected = 0.0;
            for e in 0..n0 {
                expected += self.tree.prob[f0 + e] * self.baseline[f0 + e];
            }
            let b = self.baseline[f0 + idx];
            self.baseline[f0 + idx] = vn;
            return (expected + v - b, expected + vn - b);
        }
        let info = self.tree.infoset[node] as usize;
        let off = self.tree.offset[info];
        self.catch_up(info, t);
        let base = self.top;
        self.top = base + 3 * n0;
        self.strategy_to_scratch(info, base);
        let ret = if k != 2 + player {
            for a in 0..n0 {
                self.sums[off + a] += w * self.scratch[base + a];
            }
            let x = self.draw_point(node, player);
            let idx = pick_cdf(x, &self.scratch[base..base + n0]);
            let child = self.tree.child[f0 + idx];
            let (v, vn) = self.walk_es_predict(child, player, t, w);
            let mut expected = 0.0;
            for a in 0..n0 {
                expected += self.scratch[base + a] * self.baseline[f0 + a];
            }
            let b = self.baseline[f0 + idx];
            self.baseline[f0 + idx] = vn;
            (expected + v - b, expected + vn - b)
        } else {
            let now = base + n0;
            let after = base + 2 * n0;
            for a in 0..n0 {
                let child = self.tree.child[f0 + a];
                let (v, vn) = self.walk_es_predict(child, player, t, w);
                self.scratch[now + a] = v;
                self.scratch[after + a] = vn;
                self.baseline[f0 + a] = vn;
            }
            let mut val = 0.0;
            for a in 0..n0 {
                val += self.scratch[base + a] * self.scratch[now + a];
            }
            let sign = if player == 0 { 1.0 } else { -1.0 };
            for a in 0..n0 {
                let reg = sign * (self.scratch[now + a] - val);
                self.add_regret(off + a, reg);
            }
            self.strategy_to_scratch(info, base);
            let mut next_val = 0.0;
            for a in 0..n0 {
                next_val += self.scratch[base + a] * self.scratch[after + a];
            }
            (val, next_val)
        };
        self.top = base;
        ret
    }

    // Matches solver.rs walk() with Estimator::Outcome { epsilon: 0.6 }, Baseline::None
    fn walk_os(&mut self, node: usize, player: i32, w: f64, ratio: f64) -> f64 {
        self.touches += 1;
        let k = self.tree.kind[node];
        if k == 0 {
            return self.tree.value[node];
        }
        let f0 = self.tree.first[node];
        let n0 = self.tree.count[node];
        if k == 1 {
            let x = self.rng.next_f64();
            let idx = pick_cdf(x, &self.tree.prob[f0..f0 + n0]);
            let child = self.tree.child[f0 + idx];
            return self.walk_os(child, player, w, ratio);
        }
        let info = self.tree.infoset[node] as usize;
        let off = self.tree.offset[info];
        let base = self.top;
        self.top = base + n0;
        self.strategy_to_scratch(info, base);
        let ret = if k != 2 + player {
            let wr = w * ratio;
            for a in 0..n0 {
                self.sums[off + a] += wr * self.scratch[base + a];
            }
            let x = self.rng.next_f64();
            let idx = pick_cdf(x, &self.scratch[base..base + n0]);
            let child = self.tree.child[f0 + idx];
            self.walk_os(child, player, w, ratio)
        } else {
            let a = if self.rng.next_f64() < self.os_eps {
                self.rng.below(n0)
            } else {
                let x = self.rng.next_f64();
                pick_cdf(x, &self.scratch[base..base + n0])
            };
            let qa = self.os_eps / n0 as f64 + (1.0 - self.os_eps) * self.scratch[base + a];
            let child = self.tree.child[f0 + a];
            let v = self.walk_os(child, player, w, ratio / qa);
            let now_a = v / qa;
            let val = self.scratch[base + a] * now_a;
            let sign = if player == 0 { 1.0 } else { -1.0 };
            for j in 0..n0 {
                let now_j = if j == a { now_a } else { 0.0 };
                let reg = ratio * sign * (now_j - val);
                self.add_regret(off + j, reg);
            }
            val
        };
        self.top = base;
        ret
    }

    fn step_one(&mut self) {
        let player = (self.steps % 2) as i32;
        let t = (self.steps / 2) + 1;
        let w = self.weight(t);
        if self.mode.is_os() {
            self.walk_os(0, player, w, 1.0);
        } else if self.mode.has_baseline() {
            self.walk_es_predict(0, player, t, w);
        } else {
            self.walk_es_plain(0, player, w);
        }
        self.steps += 1;
    }

    fn extract_strategies(&mut self, t_cur: u64, sigma_avg: &mut [f64], sigma_last: &mut [f64]) {
        for i in 0..self.tree.num_infosets {
            let off = self.tree.offset[i];
            let n = self.tree.info_count[i];
            let mut s = 0.0;
            for a in 0..n {
                s += self.sums[off + a];
            }
            if s > 0.0 {
                let inv = 1.0 / s;
                for a in 0..n {
                    sigma_avg[off + a] = self.sums[off + a] * inv;
                }
            } else {
                let u = 1.0 / n as f64;
                for a in 0..n {
                    sigma_avg[off + a] = u;
                }
            }
            if self.mode.has_dcfr() {
                self.catch_up(i, t_cur);
            }
            let mut s_r = 0.0;
            for a in 0..n {
                let v = self.regrets[off + a];
                if v > 0.0 {
                    sigma_last[off + a] = v;
                    s_r += v;
                } else {
                    sigma_last[off + a] = 0.0;
                }
            }
            if s_r > 0.0 {
                let inv = 1.0 / s_r;
                for a in 0..n {
                    sigma_last[off + a] *= inv;
                }
            } else {
                let u = 1.0 / n as f64;
                for a in 0..n {
                    sigma_last[off + a] = u;
                }
            }
        }
    }
}

fn make_log_grid(first: u64, budget: u64, points: usize) -> Vec<u64> {
    let mut grid = Vec::new();
    let f = (first.max(1)) as f64;
    let b = budget as f64;
    if points <= 1 || budget <= first {
        return vec![budget];
    }
    for k in 0..points {
        let v = (f * (b / f).powf(k as f64 / (points - 1) as f64)).round() as u64;
        let v = v.clamp(1, budget);
        if grid.last().copied() != Some(v) {
            grid.push(v);
        }
    }
    if grid.last().copied() != Some(budget) {
        grid.push(budget);
    }
    grid
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: th09_sample MODE TREE_BIN --clock traversals|nodes --budget N --runs R [--seed-base S] [--points K] [--first F] [--deltas ...]");
        std::process::exit(2);
    }
    let mode = Mode::parse(&args[1]);
    let mode_name = &args[1];
    let tree_path = &args[2];

    let mut clock = "traversals".to_string();
    let mut budget: u64 = 10000;
    let mut runs: usize = 10;
    let mut seed_base: u64 = 1;
    let mut points: usize = 120;
    let mut first: u64 = 0;
    let mut deltas = vec![0.25, 0.15, 0.10, 0.05];
    let mut idx = 3;
    while idx < args.len() {
        match args[idx].as_str() {
            "--clock" => { clock = args[idx + 1].clone(); idx += 2; }
            "--budget" => { budget = args[idx + 1].parse().unwrap(); idx += 2; }
            "--runs" => { runs = args[idx + 1].parse().unwrap(); idx += 2; }
            "--seed-base" => { seed_base = args[idx + 1].parse().unwrap(); idx += 2; }
            "--points" => { points = args[idx + 1].parse().unwrap(); idx += 2; }
            "--first" => { first = args[idx + 1].parse().unwrap(); idx += 2; }
            "--deltas" => { deltas = args[idx + 1].split(',').map(|s| s.parse().unwrap()).collect(); idx += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }
    let by_nodes = match clock.as_str() {
        "nodes" => true,
        "traversals" => false,
        _ => panic!("Bad clock: {}", clock),
    };
    if first == 0 {
        first = if by_nodes { (budget / 5000).max(50).min(budget) } else { (budget / 5000).max(10).min(budget) };
    }
    let grid = make_log_grid(first, budget, points);
    let ng = grid.len();

    let tree = Tree::load(tree_path);
    let mut sum_ev_avg = vec![0.0f64; ng];
    let mut sum_ev_last = vec![0.0f64; ng];
    let mut sum_nc_avg = vec![0.0f64; ng];
    let mut sum_nc_avg2 = vec![0.0f64; ng];
    let mut sum_nc_last = vec![0.0f64; ng];
    let mut sum_nodes = vec![0.0f64; ng];
    let mut sum_trav = vec![0.0f64; ng];

    let mut sigma_avg = vec![0.0f64; tree.total_actions];
    let mut sigma_last = vec![0.0f64; tree.total_actions];
    let mut br_reach = vec![0.0f64; tree.num_nodes];
    let mut br_val = vec![0.0f64; tree.num_nodes];
    let mut aval = vec![0.0f64; tree.max_act];
    let mut done_info = vec![false; tree.num_infosets];

    let mut total_nodes_all: u64 = 0;
    let mut total_step_ns: u128 = 0;

    for r in 0..runs {
        // Match lab-edf5768.exe seeding cleanly (1, 2, ... or seed_base + r)
        let seed = seed_base + r as u64;
        let mut solver = Solver::new(&tree, mode, seed);
        let mut c = 0usize;
        let t_run = Instant::now();
        let mut eval_ns: u128 = 0;
        while c < ng {
            solver.step_one();
            // For traversals clock, grid is in traversals PER PLAYER (solver.steps / 2)
            let cur = if by_nodes { solver.touches } else { solver.steps / 2 };
            while c < ng && cur >= grid[c] {
                let te = Instant::now();
                let t_cur = (solver.steps / 2) + 1;
                solver.extract_strategies(t_cur, &mut sigma_avg, &mut sigma_last);
                let eva = tree.nash_conv(&sigma_avg, true, &mut br_reach, &mut br_val, &mut aval, &mut done_info);
                let evl = tree.nash_conv(&sigma_last, true, &mut br_reach, &mut br_val, &mut aval, &mut done_info);
                let nca = tree.nash_conv(&sigma_avg, false, &mut br_reach, &mut br_val, &mut aval, &mut done_info);
                let ncl = tree.nash_conv(&sigma_last, false, &mut br_reach, &mut br_val, &mut aval, &mut done_info);
                sum_ev_avg[c] += eva;
                sum_ev_last[c] += evl;
                sum_nc_avg[c] += nca;
                sum_nc_avg2[c] += nca * nca;
                sum_nc_last[c] += ncl;
                sum_nodes[c] += solver.touches as f64;
                sum_trav[c] += (solver.steps as f64) * 0.5;
                eval_ns += te.elapsed().as_nanos();
                c += 1;
            }
        }
        total_nodes_all += solver.touches;
        let elapsed = t_run.elapsed().as_nanos();
        total_step_ns += elapsed.saturating_sub(eval_ns);
    }

    let inv_r = 1.0 / runs as f64;
    let mean_ev_avg: Vec<f64> = sum_ev_avg.iter().map(|v| v * inv_r).collect();
    let mean_ev_last: Vec<f64> = sum_ev_last.iter().map(|v| v * inv_r).collect();
    let mean_nc_avg: Vec<f64> = sum_nc_avg.iter().map(|v| v * inv_r).collect();
    let mean_nc_last: Vec<f64> = sum_nc_last.iter().map(|v| v * inv_r).collect();
    let se_nc_avg: Vec<f64> = (0..ng)
        .map(|k| {
            let m = mean_nc_avg[k];
            let var = ((sum_nc_avg2[k] * inv_r) - m * m).max(0.0);
            if runs > 1 { (var * runs as f64 / ((runs - 1) * runs) as f64).sqrt() } else { 0.0 }
        })
        .collect();
    let mean_nodes: Vec<f64> = sum_nodes.iter().map(|v| v * inv_r).collect();
    let mean_trav: Vec<f64> = sum_trav.iter().map(|v| v * inv_r).collect();
    let ns_per_node = if total_nodes_all > 0 { total_step_ns as f64 / total_nodes_all as f64 } else { 0.0 };

    // Last-crossing waits on the mean_ev_avg curve for each delta
    let mut lc_ck = Vec::new();
    let mut lc_nodes = Vec::new();
    let mut lc_trav = Vec::new();
    let mut lc_cens = Vec::new();
    for &dl in &deltas {
        let mut last_idx: Option<usize> = None;
        for k in 0..ng {
            if mean_ev_avg[k] >= dl {
                last_idx = Some(k);
            }
        }
        match last_idx {
            None => {
                lc_ck.push(format!("{}", grid[0]));
                lc_nodes.push(format!("{:.2}", mean_nodes[0]));
                lc_trav.push(format!("{:.2}", mean_trav[0]));
                lc_cens.push("false".to_string());
            }
            Some(k) if k == ng - 1 => {
                lc_ck.push(format!("{}", budget));
                lc_nodes.push(format!("{:.2}", mean_nodes[ng - 1]));
                lc_trav.push(format!("{:.2}", mean_trav[ng - 1]));
                lc_cens.push("true".to_string());
            }
            Some(k) => {
                lc_ck.push(format!("{}", grid[k + 1]));
                lc_nodes.push(format!("{:.2}", mean_nodes[k + 1]));
                lc_trav.push(format!("{:.2}", mean_trav[k + 1]));
                lc_cens.push("false".to_string());
            }
        }
    }

    let fmt_u64 = |v: &[u64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let fmt_f = |v: &[f64]| v.iter().map(|x| format!("{:.8e}", x)).collect::<Vec<_>>().join(",");
    println!(
        "{{\"mode\":\"{}\",\"eps\":{:e},\"clock\":\"{}\",\"budget\":{},\"runs\":{},\"seed_base\":{},\"ns_per_node\":{:.3},\"total_step_ms\":{:.3},\"deltas\":[{}],\"lc_ck\":[{}],\"lc_nodes\":[{}],\"lc_trav\":[{}],\"lc_cens\":[{}],\"ck\":[{}],\"mean_ev_avg\":[{}],\"mean_ev_last\":[{}],\"mean_nc_avg\":[{}],\"se_nc_avg\":[{}],\"mean_nc_last\":[{}],\"mean_nodes\":[{}],\"mean_trav\":[{}]}}",
        mode_name,
        tree.eps,
        clock,
        budget,
        runs,
        seed_base,
        ns_per_node,
        total_step_ns as f64 / 1e6,
        deltas.iter().map(|x| format!("{}", x)).collect::<Vec<_>>().join(","),
        lc_ck.join(","),
        lc_nodes.join(","),
        lc_trav.join(","),
        lc_cens.join(","),
        fmt_u64(&grid),
        fmt_f(&mean_ev_avg),
        fmt_f(&mean_ev_last),
        fmt_f(&mean_nc_avg),
        fmt_f(&se_nc_avg),
        fmt_f(&mean_nc_last),
        fmt_f(&mean_nodes),
        fmt_f(&mean_trav),
    );
}
