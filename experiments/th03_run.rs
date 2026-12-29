// CFR+ in turn, with or without a small share of prediction, on any small game in sequence form, with the last strategy's error at every pass. Topic T3.
//
//   rustc +1.100.1 --edition 2021 -C opt-level=3 -C target-cpu=native th03_run.rs -o F:/claude-hdd-scratch/theory/T03/run.exe        (th03_law.py calls it)
//   run JOBS STATES > WINDOWS
//
// The rule is the toolkit's (th_games.Rule with floor, gamma = 1 and theta), the order of additions isn't, so last digits differ. JOBS is text, for each run:
//   name passes theta | per player: sets n parent.. start.. count.. | entries, then row column value of the payoff matrix | per player: n flags (watched moves)
//   | 0 or 1 and then per player n starting sums | number of states and their passes | number of windows and their last passes | what still counts as a sum of 0
// STATES (f64): per run and state the pass, both players' regret sums (n numbers each), both players' sums of t x (what each move pays against the pass-t plan of the other).
// WINDOWS (text): name, last pass, passes, mean ln and largest value of the last strategy's error, mean ln of the average's error, passes in which a watched move stood at 0,
// the last such pass so far, passes in which a move came into play or went out of it, the last such pass so far. Errors are NashConv in payoffs. The error after pass t is that
// of the strategies of pass t + 1.
use std::io::*;

struct Side { m: usize, n: usize, parent: Vec<usize>, start: Vec<usize>, count: Vec<usize>, rows: Vec<(u32, u32)>, cols: Vec<u32>, vals: Vec<f64>, watch: Vec<usize>,
              r: Vec<f64>, last: Vec<f64>, s: Vec<f64>, x: Vec<f64>, g: Vec<f64>, sum: Vec<f64>, u: Vec<f64>, dust: f64, changed: bool }

impl Side {
    fn play(&mut self, theta: f64) {                                       // strategy s and plan x from the sums
        self.x[0] = 1.0;
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut t = 0.0;
            for i in a..b { let v = if theta == 0.0 { self.r[i] } else { (self.r[i] + theta * self.last[i]).max(0.0) }; self.s[i] = v; t += v; }
            let up = self.x[self.parent[k]];
            for i in a..b { self.s[i] = if t > 0.0 { self.s[i] / t } else { 1.0 / (b - a) as f64 }; self.x[i] = up * self.s[i]; }
        }
    }
    fn gradient(&mut self, other: &[f64]) {
        for (i, &(a, b)) in self.rows.iter().enumerate() { let mut t = 0.0; for j in a as usize..b as usize { t += self.vals[j] * other[self.cols[j] as usize]; } self.g[i] = t; }
    }
    fn best(&mut self, g: &[f64]) -> f64 {                                 // what the best answer to payoffs g gets
        self.u.copy_from_slice(g);
        for k in (0..self.m).rev() { let mut t = f64::MIN; for i in self.start[k]..self.start[k] + self.count[k] { t = t.max(self.u[i]); } self.u[self.parent[k]] += t; }
        self.u[0]
    }
    fn learn(&mut self, theta: f64) {                                      // regrets of s against the payoffs g, floor at 0
        self.u.copy_from_slice(&self.g);
        for k in (0..self.m).rev() {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut v = 0.0;
            for i in a..b { v += self.s[i] * self.u[i]; }
            for i in a..b {
                let (d, old) = (self.u[i] - v, self.r[i]);
                if theta != 0.0 { self.last[i] = d; }
                self.r[i] = (old + d).max(0.0);
                self.changed |= (old > self.dust) != (self.r[i] > self.dust);
            }
            self.u[self.parent[k]] += v;
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let mut w = text.split_whitespace();
    let mut out = BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    while let Some(name) = w.next() {
        let mut f = || w.next().unwrap().parse::<f64>().unwrap();
        let (passes, theta) = (f() as u64, f());
        let mut z: Vec<Side> = vec![];
        for _ in 0..2 {
            let (m, n) = (f() as usize, f() as usize);
            let mut v = || (0..m).map(|_| f() as usize).collect::<Vec<_>>();
            let (parent, start, count) = (v(), v(), v());
            let o = || vec![0.0; n];
            z.push(Side { m, n, parent, start, count, rows: vec![(0, 0); n], cols: vec![], vals: vec![], watch: vec![], r: o(), last: o(), s: o(), x: o(), g: o(), sum: o(), u: o(), dust: 0.0, changed: false });
        }
        let e: Vec<(usize, usize, f64)> = (0..f() as usize).map(|_| (f() as usize, f() as usize, f())).collect();
        for p in 0..2 {
            let mut e: Vec<_> = e.iter().map(|&(i, j, v)| if p == 0 { (i, j, v) } else { (j, i, -v) }).collect();
            e.sort_by_key(|&(i, j, _)| (i, j));
            for &(i, j, v) in &e { let k = z[p].cols.len() as u32; if z[p].rows[i].1 == 0 { z[p].rows[i].0 = k; } z[p].rows[i].1 = k + 1; z[p].cols.push(j as u32); z[p].vals.push(v); }
        }
        for p in 0..2 { for i in 0..z[p].n { if f() != 0.0 { z[p].watch.push(i); } } }
        if f() != 0.0 { for p in 0..2 { for i in 0..z[p].n { z[p].r[i] = f(); } } }
        let states: Vec<u64> = (0..f() as usize).map(|_| f() as u64).collect();
        let ends: Vec<u64> = (0..f() as usize).map(|_| f() as u64).collect();
        let dust = f();
        let (mut at, mut win) = (0, 0);
        let (mut n, mut ln, mut top, mut avg, mut touched, mut touch, mut changes, mut change) = (0u64, 0.0f64, 0.0f64, 0.0f64, 0u64, 0u64, 0u64, 0u64);
        let mut z1 = z.pop().unwrap();
        let mut z0 = z.pop().unwrap();
        z0.dust = dust; z1.dust = dust;
        z0.play(theta); z1.play(theta);
        z1.gradient(&z0.x);
        let mut half = 0.0;                                                // player 1's part of the last strategy's error after the pass before
        for t in 1..=passes + 1 {                                          // one pass more, for the error after the last one
            for i in 0..z1.n { z1.sum[i] += t as f64 * z1.g[i]; }          // g: against the plan of pass t
            z0.gradient(&z1.x);
            if t > 1 {
                let g = std::mem::take(&mut z0.g);
                let gap = half + z0.best(&g);
                z0.g = g;
                n += 1; ln += gap.max(1e-300).ln(); top = top.max(gap);
                if win < ends.len() && t - 1 == ends[win] {
                    println!("{name} {} {n} {:.9e} {:.9e} {:.9e} {touched} {touch} {changes} {change}", t - 1, ln / n as f64, top, avg / n as f64);
                    n = 0; ln = 0.0; top = 0.0; avg = 0.0; touched = 0; changes = 0; win += 1;
                }
            }
            if t > passes { break; }
            for i in 0..z0.n { z0.sum[i] += t as f64 * z0.g[i]; }
            let (g0, g1) = (std::mem::take(&mut z0.sum), std::mem::take(&mut z1.sum));
            let both = z0.best(&g0) + z1.best(&g1);
            avg += (both / (0.5 * t as f64 * (t as f64 + 1.0))).max(1e-300).ln();
            z0.sum = g0; z1.sum = g1;
            z0.learn(theta); z0.play(theta);
            z1.gradient(&z0.x);
            let g = std::mem::take(&mut z1.g);
            half = z1.best(&g);
            z1.g = g;
            z1.learn(theta); z1.play(theta);
            if z0.watch.iter().any(|&i| z0.r[i] <= 0.0) || z1.watch.iter().any(|&i| z1.r[i] <= 0.0) { touched += 1; touch = t; }
            if z0.changed || z1.changed { changes += 1; change = t; z0.changed = false; z1.changed = false; }
            if at < states.len() && t == states[at] {
                at += 1;
                out.write_all(&(t as f64).to_le_bytes()).unwrap();
                for v in [&z0.r, &z1.r, &z0.sum, &z1.sum] { for y in v.iter() { out.write_all(&y.to_le_bytes()).unwrap(); } }
            }
        }
    }
}
