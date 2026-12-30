// Half prediction and the pull on a small game whose payoffs may change on the way: plain runs, ladders and one jump. Topic T55.
//
//   rustc +1.100.1 --edition 2021 -C opt-level=3 -C target-cpu=native th55_run.rs -o F:/claude-hdd-scratch/theory/T55/run.exe        (th55_run.py calls it)
//   run JOB OUT
//
// JOB is text: passes | per player: sets n parent.. start.. count.. | entries K, then K times row column | sizes Z, then per size: the size, the game's payoff range, K payoffs times chance
//   | per player: n flags (sequences that only the change brings in) | arms, each: name rule first last factor end know q
//   rule half or pull. first, last: numbers of the sizes (counted from 0, largest first) it begins and ends with. factor: how many sizes further down after a rung (0: at once to the last).
//   end: a rung is done once an error in ITS game is at most end x q x its size (errors as shares of its range). know 1: the flagged sums shrink with the size at each rung.
// OUT, a line an arm: name, seconds for passes, passes, seconds for own looks, own looks, rungs R, R times (pass, 0 last strategy or 1 average taken over),
//   then for each free look: pass, error of the last strategy and of the average in the LAST size's game, as shares of its range.
// Rules as in th54_run.rs (side-2/T54.md). Players in turn. The average weighs pass t by t^5 and begins anew at each rung; the count of passes goes on.
// Own looks: passes 1, 2, .. a factor 1.2 apart, while there is a rung to finish. If the average is the better one, each set keeps the size of its sum and shares it as the average does.
// Free looks: a factor 1.05 apart. An arm ends when, in the last game, the better error is at most q x size / 3.
use std::io::Write;
use std::time::Instant;

struct Side { m: usize, n: usize, parent: Vec<usize>, start: Vec<usize>, count: Vec<usize>, rows: Vec<(u32, u32)>, cols: Vec<u32>, vals: Vec<Vec<f64>>, new: Vec<bool> }

struct Run { r: Vec<f64>, u: Vec<f64>, last: Vec<f64>, s: Vec<f64>, x: Vec<f64>, g: Vec<f64>, a: Vec<f64> }

impl Side {
    fn plan(&self, w: &[f64], s: &mut [f64], x: &mut [f64]) {                 // strategy s and plan x from w >= 0
        x[0] = 1.0;
        s[0] = 1.0;
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let t: f64 = w[a..b].iter().sum();
            let up = x[self.parent[k]];
            for i in a..b { s[i] = if t > 0.0 { w[i] / t } else { 1.0 / (b - a) as f64 }; x[i] = up * s[i]; }
        }
    }
    fn gradient(&self, z: usize, other: &[f64], g: &mut [f64]) {
        let v = &self.vals[z];
        for (i, &(a, b)) in self.rows.iter().enumerate() { let mut t = 0.0; for j in a as usize..b as usize { t += v[j] * other[self.cols[j] as usize]; } g[i] = t; }
    }
    fn best(&self, g: &mut [f64]) -> f64 {                                    // what the best answer to payoffs g gets
        for k in (0..self.m).rev() { let mut t = f64::MIN; for i in self.start[k]..self.start[k] + self.count[k] { t = t.max(g[i]); } g[self.parent[k]] += t; }
        g[0]
    }
    fn regrets(&self, g: &mut [f64], s: &[f64]) {                             // g becomes the regrets of s
        for k in (0..self.m).rev() {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut v = 0.0;
            for i in a..b { v += s[i] * g[i]; }
            for i in a..b { g[i] -= v; }
            g[self.parent[k]] += v;
        }
    }
}

fn error(side: &[Side; 2], z: usize, x: [&[f64]; 2], g: &mut [Vec<f64>; 2]) -> f64 {
    let mut e = 0.0;
    for q in 0..2 { side[q].gradient(z, x[1 - q], &mut g[q]); e += side[q].best(&mut g[q]); }
    e
}

fn fade(t: usize) -> f64 { if t <= 1 { 1.0 } else { let w = ((t - 1) as f64).powf(2.3); w / (w + 1.0) } }

fn after(t: usize, step: f64) -> usize { (t + 1).max((t as f64 * step) as usize) }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let mut w = text.split_whitespace();
    let mut word = || w.next().unwrap();
    macro_rules! num { () => { word().parse::<f64>().unwrap() } }
    macro_rules! int { () => { word().parse::<usize>().unwrap() } }
    let most = int!();
    let mut side: Vec<Side> = (0..2).map(|_| {
        let (m, n) = (int!(), int!());
        let parent = (0..m).map(|_| int!()).collect();
        let start = (0..m).map(|_| int!()).collect();
        let count = (0..m).map(|_| int!()).collect();
        Side { m, n, parent, start, count, rows: vec![], cols: vec![], vals: vec![], new: vec![] }
    }).collect();
    let cells: Vec<(usize, usize)> = (0..int!()).map(|_| (int!(), int!())).collect();
    let (mut size, mut range, mut pay) = (vec![], vec![], vec![]);
    for _ in 0..int!() {
        size.push(num!());
        range.push(num!());
        pay.push((0..cells.len()).map(|_| num!()).collect::<Vec<f64>>());
    }
    for q in 0..2 {
        let mut e: Vec<(usize, usize, usize)> = cells.iter().enumerate().map(|(c, &(i, j))| if q == 0 { (i, j, c) } else { (j, i, c) }).collect();
        e.sort();
        let s = &mut side[q];
        let mut at = 0;
        for i in 0..s.n { let from = at; while at < e.len() && e[at].0 == i { at += 1; } s.rows.push((from as u32, at as u32)); }
        s.cols = e.iter().map(|x| x.1 as u32).collect();
        s.vals = pay.iter().map(|v| e.iter().map(|x| if q == 0 { v[x.2] } else { -v[x.2] }).collect()).collect();
    }
    for q in 0..2 { side[q].new = (0..side[q].n).map(|_| int!() == 1).collect(); }
    let side: [Side; 2] = side.try_into().ok().unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    for _ in 0..int!() {
        let (name, pull) = (word().to_string(), word() == "pull");
        let (first, end_at, factor, done, know, share) = (int!(), int!(), int!(), num!(), int!() == 1, num!());
        let theta = 0.5;
        let mut run: Vec<Run> = side.iter().map(|s| {
            let o = vec![0.0; s.n];
            let mut r = Run { r: o.clone(), u: o.clone(), last: o.clone(), s: o.clone(), x: o.clone(), g: o.clone(), a: o };
            s.plan(&r.r, &mut r.s, &mut r.x);
            r
        }).collect();
        let mut g = [vec![0.0; side[0].n], vec![0.0; side[1].n]];
        let mut s2 = [vec![0.0; side[0].n], vec![0.0; side[1].n]];
        let mut y = [vec![0.0; side[0].n], vec![0.0; side[1].n]];
        let (mut z, mut t, mut own, mut free) = (first, 0usize, 1usize, 1usize);
        let (mut passes, mut looking, mut looks) = (0.0, 0.0, 0usize);
        let (mut rungs, mut seen): (Vec<(usize, usize)>, Vec<(usize, f64, f64)>) = (vec![], vec![]);
        while t < most {
            let upto = own.min(free).min(most);
            let clock = Instant::now();
            while t < upto {
                t += 1;
                let (d, ahead) = (fade(t), fade(t + 1));
                let p = if pull { 23.0 / (t as f64 + 46.0) } else { 0.0 };
                let weight = (t as f64).powi(5);
                for q in 0..2 {
                    let (one, two) = run.split_at_mut(1);
                    let (me, other) = if q == 0 { (&mut one[0], &two[0]) } else { (&mut two[0], &one[0]) };
                    let s = &side[q];
                    for i in 0..s.n { me.a[i] += weight * me.x[i]; }
                    s.gradient(z, &other.x, &mut me.g);
                    s.regrets(&mut me.g, &me.s);
                    if pull {
                        for i in 1..s.n {
                            let (r, u) = (d * me.r[i], d * me.u[i]);
                            let new = (r + me.g[i] - p * (r - u)).max(0.0);
                            me.r[i] = new;
                            me.u[i] = u + p * (new - u);
                        }
                        s.plan(&me.r, &mut me.s, &mut me.x);
                    } else {
                        for i in 1..s.n {
                            me.r[i] = (d * me.r[i] + me.g[i]).max(0.0);
                            me.last[i] = (me.r[i] + theta * me.g[i]).max(0.0);
                        }
                        s.plan(&me.last, &mut me.s, &mut me.x);
                    }
                }
                if !pull {
                    for q in 0..2 { let me = &mut run[q]; for i in 1..side[q].n { me.last[i] = (ahead * me.r[i] + theta * me.g[i]).max(0.0); } side[q].plan(&me.last, &mut me.s, &mut me.x); }
                }
            }
            passes += clock.elapsed().as_secs_f64();
            if t == own {
                own = after(own, 1.2);
                if z != end_at {
                    let clock = Instant::now();
                    let now = error(&side, z, [&run[0].x, &run[1].x], &mut g) / range[z];
                    for q in 0..2 { side[q].plan(&run[q].a, &mut s2[q], &mut y[q]); }
                    let mean = error(&side, z, [&y[0], &y[1]], &mut g) / range[z];
                    looking += clock.elapsed().as_secs_f64();
                    looks += 1;
                    if now.min(mean) <= done * share * size[z] {
                        rungs.push((t, (mean < now) as usize));
                        let to = if factor == 0 { end_at } else { (z + factor).min(end_at) };
                        let ratio = size[to] / size[z];
                        let ahead = fade(t + 1);
                        for q in 0..2 {
                            let (s, me) = (&side[q], &mut run[q]);
                            if mean < now {
                                for k in 0..s.m {
                                    let of = s.start[k]..s.start[k] + s.count[k];
                                    let mass: f64 = me.r[of.clone()].iter().sum();
                                    for i in of { me.r[i] = mass * s2[q][i]; me.u[i] = me.r[i]; me.g[i] = 0.0; }
                                }
                            }
                            if know { for i in 1..s.n { if s.new[i] { me.r[i] *= ratio; me.u[i] *= ratio; me.g[i] *= ratio; } } }
                            me.a.fill(0.0);
                            for i in 1..s.n { me.last[i] = if pull { me.r[i] } else { (ahead * me.r[i] + theta * me.g[i]).max(0.0) }; }
                            s.plan(&me.last, &mut me.s, &mut me.x);
                        }
                        z = to;
                    }
                }
            }
            if t == free || t == most {
                free = after(free, 1.05);
                let now = error(&side, end_at, [&run[0].x, &run[1].x], &mut g) / range[end_at];
                let mean = if run[0].a.iter().any(|&v| v > 0.0) {
                    for q in 0..2 { side[q].plan(&run[q].a, &mut s2[q], &mut y[q]); }
                    error(&side, end_at, [&y[0], &y[1]], &mut g) / range[end_at]
                } else { 9.0 };
                seen.push((t, now, mean));
                if z == end_at && now.min(mean) <= share * size[z] / 3.0 { break; }
            }
        }
        write!(out, "{name} {passes:.7} {t} {looking:.7} {looks} {}", rungs.len()).unwrap();
        for (t, k) in rungs { write!(out, " {t} {k}").unwrap(); }
        for (t, a, b) in seen { write!(out, " {t} {a:.6e} {b:.6e}").unwrap(); }
        writeln!(out).unwrap();
    }
}
