// Standalone external-sampling & outcome-sampling MCCFR for Theory Batch 2 (T7).
// Adapted from topics/theory/batch-01/T2-recount/sampler.rs:
//   - Dynamic Vec<f64> (no hardcoded [0.0; 64] limit)
//   - Modes: "es" (external sampling, plain regret matching) and "os:EPS" (outcome sampling, e.g. os:0.6)
//   - Uniform fallback on zero-sum regrets (and in Python reader on zero-reach infosets)
//
// Usage:
//   th07_sampler.exe <es|os:EPS> TREE_BIN OUT_BIN TRAVERSALS SEED...
//
// TREE_BIN format (little-endian):
//   i32[4]: [num_nodes, num_edges, total_seqs, reserved]
//   i32[num_nodes]: kind (0=end, 1=chance, 2=p0, 3=p1)
//   i32[num_nodes]: first edge index
//   i32[num_nodes]: edge count
//   i32[num_nodes]: first sequence index (in combined p0+p1 seq array, 0 for non-decision)
//   i32[num_edges]: child node index
//   f64[num_nodes]: terminal value (to p0)
//   f64[num_edges]: chance edge probability
//
// OUT_BIN format:
//   For each seed: f64[total_seqs] cumulative strategy sum (p0 then p1).

use std::io::{Read, Write};

struct Tree {
    kind: Vec<i32>,
    first: Vec<i32>,
    count: Vec<i32>,
    seq: Vec<i32>,
    value: Vec<f64>,
    child: Vec<i32>,
    prob: Vec<f64>,
    r: Vec<f64>,
    s: Vec<f64>,
    z: u64,
}

impl Tree {
    #[inline]
    fn u(&mut self) -> f64 {
        self.z = self.z.wrapping_add(0x9E3779B97F4A7C15);
        let mut x = self.z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    #[inline]
    fn play(&self, a: usize, n: usize, q: &mut [f64]) {
        let mut t = 0.0;
        for i in 0..n {
            let v = self.r[a + i];
            if v > 0.0 {
                t += v;
            }
        }
        if t > 0.0 {
            let inv = 1.0 / t;
            for i in 0..n {
                let v = self.r[a + i];
                q[i] = if v > 0.0 { v * inv } else { 0.0 };
            }
        } else {
            let u = 1.0 / n as f64;
            for i in 0..n {
                q[i] = u;
            }
        }
    }

    #[inline]
    fn sample_index(&mut self, probs: &[f64]) -> usize {
        let mut x = self.u();
        let n = probs.len();
        let mut i = 0;
        while i + 1 < n && x >= probs[i] {
            x -= probs[i];
            i += 1;
        }
        i
    }

    fn walk_es(&mut self, h: usize, p: i32) -> f64 {
        let k = self.kind[h];
        if k == 0 {
            return if p == 0 { self.value[h] } else { -self.value[h] };
        }
        let f = self.first[h] as usize;
        let n = self.count[h] as usize;
        let mut q = vec![0.0; n];
        if k == 1 {
            q.copy_from_slice(&self.prob[f..f + n]);
        } else {
            self.play(self.seq[h] as usize, n, &mut q);
        }
        if k == 2 + p {
            let mut v = 0.0;
            let mut w = vec![0.0; n];
            for i in 0..n {
                w[i] = self.walk_es(self.child[f + i] as usize, p);
                v += q[i] * w[i];
            }
            let base = self.seq[h] as usize;
            for i in 0..n {
                self.r[base + i] += w[i] - v;
            }
            return v;
        }
        if k > 1 {
            let base = self.seq[h] as usize;
            for i in 0..n {
                self.s[base + i] += q[i];
            }
        }
        let idx = self.sample_index(&q);
        self.walk_es(self.child[f + idx] as usize, p)
    }

    // Outcome sampling MCCFR (Lanctot et al. 2009).
    // Returns (u_leaf_to_p, p_tail, s_tail) where p_tail is product of player p's
    // strategy probabilities below h, and s_tail is product of player p's sample
    // probabilities below h. Chance and opponent probabilities cancel because they
    // are sampled directly from their true distributions.
    // Average strategy is updated at opponent nodes with weight 1 / s_i, matching
    // external sampling's expectation: sum_{h in I} pi_c(h) * pi_{-p}(h) * q[a].
    fn walk_os(&mut self, h: usize, p: i32, s_i: f64, eps: f64) -> (f64, f64, f64) {
        let k = self.kind[h];
        if k == 0 {
            let u = if p == 0 { self.value[h] } else { -self.value[h] };
            return (u, 1.0, 1.0);
        }
        let f = self.first[h] as usize;
        let n = self.count[h] as usize;
        if k == 1 {
            let mut x = self.u();
            let mut idx = 0;
            while idx + 1 < n && x >= self.prob[f + idx] {
                x -= self.prob[f + idx];
                idx += 1;
            }
            return self.walk_os(self.child[f + idx] as usize, p, s_i, eps);
        }
        let base = self.seq[h] as usize;
        let mut q = vec![0.0; n];
        self.play(base, n, &mut q);
        if k == 2 + p {
            let mut qs = vec![0.0; n];
            let uni = eps / n as f64;
            let keep = 1.0 - eps;
            for i in 0..n {
                qs[i] = uni + keep * q[i];
            }
            let idx = self.sample_index(&qs);
            let child_node = self.child[f + idx] as usize;
            let (u_leaf, p_tail, s_tail) = self.walk_os(child_node, p, s_i * qs[idx], eps);
            let denom = s_i * qs[idx] * s_tail;
            if denom > 0.0 {
                let w = u_leaf * p_tail / denom;
                let qa = q[idx];
                let minus = -w * qa;
                for i in 0..n {
                    self.r[base + i] += minus;
                }
                self.r[base + idx] += w;
            }
            return (u_leaf, p_tail * q[idx], s_tail * qs[idx]);
        }
        // Opponent node: update opponent's cumulative strategy with weight 1 / s_i
        if s_i > 0.0 {
            let wt = 1.0 / s_i;
            for i in 0..n {
                self.s[base + i] += wt * q[i];
            }
        }
        let idx = self.sample_index(&q);
        self.walk_os(self.child[f + idx] as usize, p, s_i, eps)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("Usage: th07_sampler <es|os:EPS> TREE OUT TRAVERSALS SEED...");
        std::process::exit(2);
    }
    let mode = &args[1];
    let eps: Option<f64> = if mode == "es" {
        None
    } else if let Some(rest) = mode.strip_prefix("os:") {
        let e: f64 = rest.parse().expect("invalid OS epsilon");
        assert!(e > 0.0 && e <= 1.0, "OS epsilon must be in (0, 1]");
        Some(e)
    } else {
        panic!("unknown mode: {mode} (expected es or os:EPS)");
    };

    let mut buf = Vec::new();
    std::fs::File::open(&args[2])
        .expect("open tree")
        .read_to_end(&mut buf)
        .expect("read tree");
    let mut at = 0usize;
    let mut read_i32 = |cnt: usize| -> Vec<i32> {
        let v: Vec<i32> = buf[at..at + 4 * cnt]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += 4 * cnt;
        v
    };
    let hdr = read_i32(4);
    let (n, e, m) = (hdr[0] as usize, hdr[1] as usize, hdr[2] as usize);
    let kind = read_i32(n);
    let first = read_i32(n);
    let count = read_i32(n);
    let seq = read_i32(n);
    let child = read_i32(e);
    let mut read_f64 = |cnt: usize| -> Vec<f64> {
        let v: Vec<f64> = buf[at..at + 8 * cnt]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += 8 * cnt;
        v
    };
    let value = read_f64(n);
    let prob = read_f64(e);
    assert_eq!(at, buf.len(), "trailing bytes in tree file");

    let mut tree = Tree {
        kind,
        first,
        count,
        seq,
        value,
        child,
        prob,
        r: vec![0.0; m],
        s: vec![0.0; m],
        z: 0,
    };
    let traversals: u64 = args[4].parse().expect("invalid traversals");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[3]).expect("create out"));

    for seed_str in &args[5..] {
        let seed: u64 = seed_str.parse().expect("invalid seed");
        tree.r.fill(0.0);
        tree.s.fill(0.0);
        tree.z = seed.wrapping_mul(0xD1342543DE82EF95);
        match eps {
            None => {
                for _ in 0..traversals {
                    tree.walk_es(0, 0);
                    tree.walk_es(0, 1);
                }
            }
            Some(ep) => {
                for _ in 0..traversals {
                    tree.walk_os(0, 0, 1.0, ep);
                    tree.walk_os(0, 1, 1.0, ep);
                }
            }
        }
        for v in &tree.s {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}
