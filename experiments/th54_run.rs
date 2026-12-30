// The pull towards the run's own average beside half prediction, in ONE program, on any small game in sequence form. Topic T54.
//
//   rustc +1.100.1 --edition 2021 -C opt-level=3 -C target-cpu=native th54_run.rs -o F:/claude-hdd-scratch/theory/T54/run.exe        (th54_run.py calls it)
//   run JOB OUT
//
// JOB is text: passes, number of looks and the passes they come after | per player: sets n parent.. start.. count.. | entries, then row column value of the payoff matrix
//   | per player: n flags (watched moves) | 0 or 1 and then per player n sums to start from | arms, each: name kind value growth sparse
//   kind: guess (value = weight of the prediction, 0: none), const (value = c), log (value = c / log10(t + 1)), restart (half prediction with restarts: value = share, growth, sparse 0 or 1)
// OUT, a line for each arm: name, seconds for the passes alone, last pass after which a watched move still had a share, both players' added sums after pass 100 (or the last), then for each
//   look four numbers: passes spent by then, and the errors of the last strategy, of the average weighed by t^5 and of a third one. Third: for the pull the average that weighs each pass by the
//   pull's own share p ("own clock"), for `restart` the strategy it last went on from, for `guess` the t^5 average again. Errors are NashConv in payoffs.
//
// One pass t = 1, 2, ..., players in turn, player 2 meets player 1's new strategy. d = 1 in pass 1, else w / (w + 1) with w = (t - 1)^2.3. r: regrets of the player's present strategy.
//   pull      R <- [d R + r - p (d R - d U)]+     U <- d U + p (R - d U)     p = c / (t + 2 c)     plays R / its sum
//   guess     R <- [d R + r]+     plays [d' R + value r]+ / its sum in the next pass, d' being the next pass's d. This is pdcfr+/guess:cur:1:value (th_games.Rule)
//   restart   as guess 0.5. After a pass, when a check is due: A = the plain average of the plans played since the last restart (at a set where it or the sums are 0: the present play;
//             with `sparse` without the moves that the present play leaves out). If its error is at most `value` times the error at the last restart: if the present play is better still, only
//             A begins anew. Else every set keeps its sum of R and shares it as A does, and the next prediction is 0. Checks after 1 pass since the last restart, then max(n + 1, growth n).
//             Each error worked out for this counts as a pass (one at the start, one a check, one more at a success). This is /restart-avg:value:growth of the lab's program
// The strategies after pass t are those that pass t + 1 plays. Uniform where the sum is 0.
use std::io::Write;
use std::time::Instant;

struct Side { m: usize, n: usize, parent: Vec<usize>, start: Vec<usize>, count: Vec<usize>, rows: Vec<(u32, u32)>, cols: Vec<u32>, vals: Vec<f64>, watch: Vec<usize> }

#[derive(Clone)]
struct Run { sum: Vec<f64>, from: Vec<f64>, r: Vec<f64>, u: Vec<f64>, last: Vec<f64>, s: Vec<f64>, x: Vec<f64>, g: Vec<f64>, a: Vec<f64>, b: Vec<f64> }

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
    fn gradient(&self, other: &[f64], g: &mut [f64]) {
        for (i, &(a, b)) in self.rows.iter().enumerate() { let mut t = 0.0; for j in a as usize..b as usize { t += self.vals[j] * other[self.cols[j] as usize]; } g[i] = t; }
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

fn error(side: &[Side; 2], x: [&[f64]; 2], g: &mut [Vec<f64>; 2]) -> f64 {
    let mut e = 0.0;
    for q in 0..2 { side[q].gradient(x[1 - q], &mut g[q]); e += side[q].best(&mut g[q]); }
    e
}

fn fade(t: usize) -> f64 { if t <= 1 { 1.0 } else { let w = ((t - 1) as f64).powf(2.3); w / (w + 1.0) } }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let mut w = text.split_whitespace();
    let mut word = || w.next().unwrap();
    macro_rules! num { () => { word().parse::<f64>().unwrap() } }
    macro_rules! int { () => { word().parse::<usize>().unwrap() } }
    let most = int!();
    let looks: Vec<usize> = (0..int!()).map(|_| int!()).collect();
    let mut side: Vec<Side> = (0..2).map(|_| {
        let (m, n) = (int!(), int!());
        let parent = (0..m).map(|_| int!()).collect();
        let start = (0..m).map(|_| int!()).collect();
        let count = (0..m).map(|_| int!()).collect();
        Side { m, n, parent, start, count, rows: vec![], cols: vec![], vals: vec![], watch: vec![] }
    }).collect();
    let entries: Vec<(usize, usize, f64)> = (0..int!()).map(|_| (int!(), int!(), num!())).collect();
    for q in 0..2 {
        let mut e: Vec<(usize, usize, f64)> = entries.iter().map(|&(i, j, v)| if q == 0 { (i, j, v) } else { (j, i, -v) }).collect();
        e.sort_by_key(|&(i, j, _)| (i, j));
        let s = &mut side[q];
        let mut at = 0;
        for i in 0..s.n { let from = at; while at < e.len() && e[at].0 == i { at += 1; } s.rows.push((from as u32, at as u32)); }
        s.cols = e.iter().map(|x| x.1 as u32).collect();
        s.vals = e.iter().map(|x| x.2).collect();
    }
    for q in 0..2 { let n = side[q].n; side[q].watch = (0..n).filter_map(|i| if int!() == 1 { Some(i) } else { None }).collect(); }
    let side: [Side; 2] = side.try_into().ok().unwrap();
    let begin: Option<Vec<Vec<f64>>> = if int!() == 1 { Some(side.iter().map(|s| (0..s.n).map(|_| num!()).collect()).collect()) } else { None };
    let range = { let v = |f: fn(f64, f64) -> f64, z| entries.iter().map(|e| e.2).fold(z, f); v(f64::max, 0.0) - v(f64::min, 0.0) };
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    for _ in 0..int!() {
        let (name, kind, value, growth, sparse) = (word().to_string(), word().to_string(), num!(), num!(), int!() == 1);
        let restarts = kind == "restart";
        let (theta, share) = if restarts { (0.5, value) } else { (value, 0.0) };
        let mut run: Vec<Run> = side.iter().enumerate().map(|(q, s)| {
            let z = vec![0.0; s.n];
            let mut r = Run { sum: z.clone(), from: z.clone(), r: z.clone(), u: z.clone(), last: z.clone(), s: z.clone(), x: z.clone(), g: z.clone(), a: z.clone(), b: z.clone() };
            if let Some(b) = &begin { r.r = b[q].clone(); r.u = b[q].clone(); }
            s.plan(&r.r, &mut r.s, &mut r.x);
            r
        }).collect();
        let pull = kind == "const" || kind == "log";
        let (mut errors, mut seconds, mut out_at, mut next, mut early) = (vec![], 0.0, 0, 0, 0.0);
        let (mut gap, mut count, mut due, mut spent, mut has) = (f64::NAN, 0usize, 1usize, 0usize, false);
        let mut g = [vec![0.0; side[0].n], vec![0.0; side[1].n]];
        let mut z = [vec![0.0; side[0].n], vec![0.0; side[1].n]];
        let mut y = [vec![0.0; side[0].n], vec![0.0; side[1].n]];
        let mut clock = Instant::now();
        for t in 1..=most {
            if spent >= most { break; }
            spent += 1;
            let (d, ahead) = (fade(t), fade(t + 1));
            let c = if kind == "log" { value * ((t + 1) as f64).log10() } else { value };
            let p = if pull { c / (t as f64 + 2.0 * c) } else { 0.0 };
            let weight = (t as f64).powi(5);
            for q in 0..2 {
                let (one, two) = run.split_at_mut(1);
                let (me, other) = if q == 0 { (&mut one[0], &two[0]) } else { (&mut two[0], &one[0]) };
                let s = &side[q];
                for i in 0..s.n { me.a[i] += weight * me.x[i]; }
                if pull && looks.len() > 1 { let part = if t == 1 { 1.0 } else { p }; for i in 0..s.n { me.b[i] += part * (me.x[i] - me.b[i]); } }
                if restarts { for i in 0..s.n { me.sum[i] += me.x[i]; } }
                s.gradient(&other.x, &mut me.g);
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
                        me.last[i] = (me.r[i] + theta * me.g[i]).max(0.0);      // what player 2 meets in this pass: the sums aren't faded yet
                    }
                    s.plan(&me.last, &mut me.s, &mut me.x);
                }
            }
            if !pull && theta != 0.0 {                                          // what the next pass plays: with the sums faded
                for q in 0..2 { let me = &mut run[q]; for i in 1..side[q].n { me.last[i] = (ahead * me.r[i] + theta * me.g[i]).max(0.0); } side[q].plan(&me.last, &mut me.s, &mut me.x); }
            }
            if restarts {
                if t == 1 { gap = error(&side, [&run[0].x, &run[1].x], &mut g); spent += 1; }
                count += 1;
                if count >= due && gap > 1e-15 * range {
                    due = (count + 1).max((count as f64 * growth) as usize);
                    for q in 0..2 {                                             // z: the strategy to go on from, y: its plan
                        let (s, me) = (&side[q], &run[q]);
                        z[q].copy_from_slice(&me.s);
                        for k in 0..s.m {
                            let of = s.start[k]..s.start[k] + s.count[k];
                            let w = |i: usize| if sparse && me.s[i] <= 0.0 { 0.0 } else { me.sum[i] };
                            let (total, mass): (f64, f64) = (of.clone().map(w).sum(), me.r[of.clone()].iter().sum());
                            if total > 0.0 && mass > 0.0 { for i in of { z[q][i] = w(i) / total; } }
                        }
                        y[q][0] = 1.0;
                        for k in 0..s.m { let up = y[q][s.parent[k]]; for i in s.start[k]..s.start[k] + s.count[k] { y[q][i] = up * z[q][i]; } }
                    }
                    let e = error(&side, [&y[0], &y[1]], &mut g);
                    spent += 1;
                    if e <= share * gap {
                        let now = error(&side, [&run[0].x, &run[1].x], &mut g);
                        spent += 1;
                        has = true;
                        gap = e.min(now);
                        for q in 0..2 {
                            let (s, me) = (&side[q], &mut run[q]);
                            if now >= e {
                                for k in 0..s.m {
                                    let of = s.start[k]..s.start[k] + s.count[k];
                                    let (total, mass): (f64, f64) = (of.clone().map(|i| if sparse && me.s[i] <= 0.0 { 0.0 } else { me.sum[i] }).sum(), me.r[of.clone()].iter().sum());
                                    if total > 0.0 && mass > 0.0 { for i in of { me.r[i] = z[q][i] * mass; me.g[i] = 0.0; } }
                                }
                                for i in 1..s.n { me.last[i] = (ahead * me.r[i] + theta * me.g[i]).max(0.0); }
                                s.plan(&me.last, &mut me.s, &mut me.x);
                            }
                            me.from.copy_from_slice(&me.x);
                            me.sum.fill(0.0);
                        }
                        (count, due) = (0, 1);
                    }
                }
            }
            if t <= 100 { early = run.iter().map(|m| m.r.iter().sum::<f64>()).sum(); }
            for q in 0..2 { if side[q].watch.iter().any(|&i| run[q].s[i] > 0.0) { out_at = t; } }
            if next < looks.len() && looks[next] <= spent {
                seconds += clock.elapsed().as_secs_f64();
                while next < looks.len() && looks[next] <= spent { next += 1; }
                errors.push(spent as f64);
                errors.push(error(&side, [&run[0].x, &run[1].x], &mut g));
                for own in [false, true] {
                    if own && restarts { errors.push(if has { error(&side, [&run[0].from, &run[1].from], &mut g) } else { errors[errors.len() - 1] }); continue; }
                    for q in 0..2 { side[q].plan(if own && pull { &run[q].b } else { &run[q].a }, &mut z[q], &mut y[q]); }
                    errors.push(error(&side, [&y[0], &y[1]], &mut g));
                }
                clock = Instant::now();
            }
        }
        write!(out, "{name} {seconds:.6} {out_at} {early:.6e}").unwrap();
        for e in errors { write!(out, " {e:.6e}").unwrap(); }
        writeln!(out).unwrap();
    }
}
