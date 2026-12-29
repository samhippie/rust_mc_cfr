//! Full passes of a CFR rule (th_games.Rule, players in turn) on small games in sequence form, many games and rules in one call. Topic T5.
//!
//!   rustc +1.100.1 --edition 2021 -C opt-level=3 -C target-cpu=native th05_run.rs -o F:/claude-hdd-scratch/theory/T05/run.exe      (th05_free.py does it)
//!   run GAMES JOBS OUT
//!
//! GAMES, numbers of 8 bytes: per game and player  m n parent[m] count[m]  and as f64 partner[n], then per game  entries row[] column[]  and as f64 value[].
//! JOBS, a line each:  game alpha beta gamma floor theta | share until fall | pass pass ...          alpha or beta "-": no discount.
//! Up to pass `until` each player meets the other's plan and, in a share, the other's partner plan (an erring player). fall 0: the share stays as
//! it is till then, 1: it falls to 0 in a straight line.
//! OUT, f64: per job and pass player 0's R, m, X and then player 1's, as th_games.State has them. Sums are added in another order than there.
use std::io::Write;

struct Side { m: usize, parent: Vec<usize>, start: Vec<usize>, row: Vec<usize>, col: Vec<u32>, val: Vec<f64>, gift: Vec<f64>,
              r: Vec<f64>, last: Vec<f64>, sum: Vec<f64>, s: Vec<f64>, x: Vec<f64>, u: Vec<f64> }

impl Side {
    fn play(&mut self, theta: f64) {                                       // strategy s and plan x from R + theta m
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k + 1]);
            let mut t = 0.0;
            for i in a..b { let v = (self.r[i] + theta * self.last[i]).max(0.0); self.s[i] = v; t += v; }
            let up = self.x[self.parent[k]];
            for i in a..b { self.s[i] = if t > 0.0 { self.s[i] / t } else { 1.0 / (b - a) as f64 }; self.x[i] = up * self.s[i]; }
        }
    }
    fn learn(&mut self, other: &[f64], share: f64, floor: bool) {          // regrets of s against the plan `other`, and the partner in a share
        for i in 0..self.u.len() {
            let mut t = 0.0;
            for j in self.row[i]..self.row[i + 1] { t += self.val[j] * other[self.col[j] as usize]; }
            self.u[i] = if share > 0.0 { (1.0 - share) * t + share * self.gift[i] } else { t };
        }
        for k in (0..self.m).rev() {
            let (a, b) = (self.start[k], self.start[k + 1]);
            let mut v = 0.0;
            for i in a..b { v += self.s[i] * self.u[i]; }
            for i in a..b { let d = self.u[i] - v; self.last[i] = d; self.r[i] += d; if floor { self.r[i] = self.r[i].max(0.0); } }
            self.u[self.parent[k]] += v;
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let words: Vec<[u8; 8]> = raw.chunks_exact(8).map(|b| b.try_into().unwrap()).collect();
    let mut at = 0;
    let mut whole = |n: usize| { at += n; words[at - n..at].iter().map(|b| i64::from_le_bytes(*b) as usize).collect::<Vec<_>>() };
    let real = |v: Vec<usize>| v.into_iter().map(|b| f64::from_bits(b as u64)).collect::<Vec<f64>>();
    let mut games: Vec<[Side; 2]> = vec![];
    let count = whole(1)[0];
    for _ in 0..count {
        let mut sides = vec![];
        let mut partner = vec![];
        for _ in 0..2 {
            let size = whole(2);
            let (m, n) = (size[0], size[1]);
            let (parent, c) = (whole(m), whole(m));
            partner.push(real(whole(n)));
            let mut start = vec![1];
            for k in 0..m { start.push(start[k] + c[k]); }
            let o = vec![0.0; n];
            let mut x = o.clone();
            x[0] = 1.0;
            sides.push(Side { m, parent, start, row: vec![0; n + 1], col: vec![], val: vec![], gift: o.clone(), r: o.clone(), last: o.clone(), sum: o.clone(), s: x.clone(), x, u: o });
        }
        let e = whole(1)[0];
        let (rows, cols, vals) = (whole(e), whole(e), real(whole(e)));
        for p in 0..2 {
            let mut z: Vec<(usize, usize, f64)> = (0..e).map(|i| if p == 0 { (rows[i], cols[i], vals[i]) } else { (cols[i], rows[i], -vals[i]) }).collect();
            z.sort_by_key(|&(i, j, _)| (i, j));
            for (i, j, v) in z {
                sides[p].row[i + 1] += 1;
                sides[p].col.push(j as u32);
                sides[p].val.push(v);
                sides[p].gift[i] += v * partner[1 - p][j];
            }
            for i in 0..sides[p].u.len() { sides[p].row[i + 1] += sides[p].row[i]; }
        }
        games.push(sides.try_into().ok().unwrap());
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
    for line in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let parts: Vec<Vec<&str>> = line.split('|').map(|p| p.split_whitespace().collect()).collect();
        let f = |s: &str| s.parse::<f64>().ok();                           // "-" is None
        let (alpha, beta, gamma, floor, theta) = (f(parts[0][1]), f(parts[0][2]), f(parts[0][3]).unwrap(), parts[0][4] == "1", f(parts[0][5]).unwrap());
        let (share, until, fall) = (f(parts[1][0]).unwrap(), f(parts[1][1]).unwrap(), f(parts[1][2]).unwrap());
        let marks: Vec<u64> = parts[2].iter().map(|s| s.parse().unwrap()).collect();
        let [one, two] = &mut games[parts[0][0].parse::<usize>().unwrap()];
        for z in [&mut *one, &mut *two] { for v in [&mut z.r, &mut z.last, &mut z.sum] { v.fill(0.0); } }
        for t in 1..=*marks.last().unwrap() {
            let (before, w) = ((t - 1) as f64, (t as f64).powf(gamma));
            let e = if (t as f64) <= until { share * (1.0 - fall * before / until) } else { 0.0 };
            for z in [&mut *one, &mut *two] {
                if t > 1 && (alpha.is_some() || beta.is_some()) {
                    let d = |a: Option<f64>| a.map_or(1.0, |a| { let c = before.powf(a); c / (c + 1.0) });
                    let (up, down) = (d(alpha), d(beta));
                    for v in z.r.iter_mut() { *v *= if *v > 0.0 { up } else { down }; }
                }
                z.play(theta);
                for i in 0..z.x.len() { z.sum[i] += w * z.x[i]; }
            }
            one.learn(&two.x, e, floor);
            one.play(theta);                                               // player 1 meets player 0's next strategy
            two.learn(&one.x, e, floor);
            if marks.contains(&t) {
                for z in [&*one, &*two] { for v in [&z.r, &z.last, &z.sum] { for y in v.iter() { out.write_all(&y.to_le_bytes()).unwrap(); } } }
            }
        }
    }
}
