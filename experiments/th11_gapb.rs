// Topic T11-B: Standalone exact Gap (b) cut-term ratio runner for PCFR+ (theta=0.5, floor=true, gamma=1).
//
// Matches th08_run.rs's exact alternating half-prediction updates and adds snapshot ratio measurements at
// `snap_pass` (10k) and `passes` (100k):
//   nocut_k  = 0.5 * sum_{t=1}^T ||r_t - r_{t-1}||^2 + 0.5 * ||r_T||^2
//   r2_k     = ||R_T||^2
//   ratio_k  = r2_k / nocut_k   (0 if nocut_k == 0)
//   cut_k    = sum_{t=1}^T (-2 * e_t . r_t - ||c_t||^2),  e_t = [-(R_{t-1} + 0.5*r_{t-1})]^+
//   resid_k  = |r2_k - (nocut_k + cut_k)|
//
// Compile (via th_slot.py):
//   rustc --edition 2021 -C opt-level=3 -C target-cpu=native th11_gapb.rs -o F:/claude-hdd-scratch/theory/T11/th11_gapb.exe
//
// Job text format (matches th08_run.rs + snap_pass right after passes):
//   name snap_pass passes range size exec_eps seed_tag
//   [for p in 0,1]: m n parent[m] start[m] count[m]
//   nnz [i j v]...
//   [for p in 0,1]: come_nnz [info_idx other_seq prob]...
//
// Output (stdout, one line per job):
//   JOB name snap passes range size exec_eps e_final e_avg_final max_r final_r
//       max_cut max_raw_ex max_resid
//       max_ratio_snap max_ratio_final ratio_snap_at_worst_final ratio_growth_max ratio_growth_same
//       worst_p worst_k worst_r2 worst_nocut worst_cut
//       max_phi_drop min_id2_margin max_w_ratio max_w_ratio_large nan_flag wall_s

use std::io::Write;
use std::time::Instant;

const THETA: f64 = 0.5;

struct Side {
    m: usize,
    n: usize,
    parent: Vec<usize>,
    start: Vec<usize>,
    count: Vec<usize>,
    rows: Vec<(u32, u32)>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    r: Vec<f64>,
    last: Vec<f64>,
    raw_s: Vec<f64>,
    s: Vec<f64>,
    x: Vec<f64>,
    g: Vec<f64>,
    sum: Vec<f64>,
    u: Vec<f64>,
    s_tot: Vec<f64>,
    prev_s_tot: Vec<f64>,
    prev_w: Vec<f64>,
    d_prev: Vec<f64>,
    phi_prev: Vec<f64>,
    sum_dr2: Vec<f64>,
    sum_cut: Vec<f64>,
    ratio_snap: Vec<f64>,
    max_w_ratio: f64,
    max_w_ratio_large: f64,
    max_r_norm: f64,
    max_phi_drop: f64,
    min_id2_margin: f64,
}

impl Side {
    fn new(m: usize, n: usize, parent: Vec<usize>, start: Vec<usize>, count: Vec<usize>) -> Self {
        let o = || vec![0.0; n];
        let om = || vec![0.0; m];
        Side {
            m, n, parent, start, count,
            rows: vec![(0, 0); n], cols: vec![], vals: vec![],
            r: o(), last: o(), raw_s: o(), s: o(), x: o(), g: o(), sum: o(), u: o(),
            s_tot: om(), prev_s_tot: om(), prev_w: om(),
            d_prev: o(), phi_prev: om(), sum_dr2: om(), sum_cut: om(),
            ratio_snap: om(),
            max_w_ratio: 1.0, max_w_ratio_large: 1.0,
            max_r_norm: 0.0, max_phi_drop: 0.0, min_id2_margin: f64::INFINITY,
        }
    }

    fn play(&mut self, exec_eps: f64) {
        self.x[0] = 1.0;
        self.s[0] = 1.0;
        self.raw_s[0] = 1.0;
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut tot = 0.0;
            for i in a..b {
                let v = (self.r[i] + THETA * self.last[i]).max(0.0);
                self.raw_s[i] = v;
                tot += v;
            }
            self.s_tot[k] = tot;
            let up = self.x[self.parent[k]];
            let inv_n = 1.0 / (b - a) as f64;
            for i in a..b {
                let rs = if tot > 0.0 { self.raw_s[i] / tot } else { inv_n };
                self.raw_s[i] = rs;
                let es = if exec_eps > 0.0 { (1.0 - exec_eps) * rs + exec_eps * inv_n } else { rs };
                self.s[i] = es;
                self.x[i] = up * es;
            }
        }
    }

    fn update_gap_a(&mut self, range: f64, t: u64) {
        if range <= 0.0 { return; }
        for k in 0..self.m {
            let s_cur = self.s_tot[k];
            let s_old = self.prev_s_tot[k];
            let w_cur = if s_cur > 0.0 { self.x[self.parent[k]] / s_cur } else { 0.0 };
            let w_old = self.prev_w[k];
            if t >= 2 && s_old > 1e-15 * range && s_cur > 1e-15 * range && w_old > 1e-30 {
                let wr = w_cur / w_old;
                if wr > self.max_w_ratio { self.max_w_ratio = wr; }
                let n_i = self.count[k] as f64;
                if self.phi_prev[k] > 0.0 && self.phi_prev[k].sqrt() >= 10.0 * n_i * range {
                    if wr > self.max_w_ratio_large { self.max_w_ratio_large = wr; }
                }
            }
            self.prev_s_tot[k] = s_cur;
            self.prev_w[k] = w_cur;
        }
    }

    fn gradient(&mut self, other: &[f64]) {
        for (i, &(a, b)) in self.rows.iter().enumerate() {
            let mut t = 0.0;
            for j in a as usize..b as usize {
                t += self.vals[j] * other[self.cols[j] as usize];
            }
            self.g[i] = t;
        }
    }

    fn best(&mut self, g: &[f64], exec_eps: f64) -> f64 {
        self.u.copy_from_slice(g);
        for k in (0..self.m).rev() {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut top = f64::NEG_INFINITY;
            let mut sum = 0.0;
            for i in a..b {
                let v = self.u[i];
                if v > top { top = v; }
                sum += v;
            }
            let val = if exec_eps > 0.0 {
                (1.0 - exec_eps) * top + exec_eps * (sum / (b - a) as f64)
            } else {
                top
            };
            self.u[self.parent[k]] += val;
        }
        self.u[0]
    }

    fn learn(&mut self) {
        self.u.copy_from_slice(&self.g);
        for k in (0..self.m).rev() {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut v_exec = 0.0;
            let mut v_raw = 0.0;
            for i in a..b {
                v_exec += self.s[i] * self.u[i];
                v_raw += self.raw_s[i] * self.u[i];
            }
            let mut r_norm2 = 0.0;
            let mut d_norm2 = 0.0;
            let mut dm_norm2 = 0.0;
            let mut dp_norm2 = 0.0;
            let mut dr2 = 0.0;
            let mut cut_t = 0.0;
            let mut s_g = 0.0;
            for i in a..b {
                let d = self.u[i] - v_raw;
                let old_r = self.r[i];
                let old_m = self.last[i];
                let new_r = (old_r + d).max(0.0);
                let delta = new_r - old_r;
                let c = new_r - (old_r + d);
                let e = (-(old_r + THETA * old_m)).max(0.0);
                let dr = d - old_m;
                dr2 += dr * dr;
                cut_t += -2.0 * e * d - c * c;
                let dp = delta.max(0.0);
                d_norm2 += delta * delta;
                dm_norm2 += self.d_prev[i] * self.d_prev[i];
                dp_norm2 += dp * dp;
                s_g += (new_r + THETA * d).max(0.0) * d;
                self.d_prev[i] = delta;
                self.last[i] = d;
                self.r[i] = new_r;
                r_norm2 += new_r * new_r;
            }
            let r_norm = r_norm2.sqrt();
            let phi = r_norm2 - 0.5 * d_norm2;
            let drop = self.phi_prev[k] - phi;
            if drop > self.max_phi_drop { self.max_phi_drop = drop; }
            self.phi_prev[k] = phi;
            let id2_margin = s_g - (0.75 * d_norm2 - 0.25 * dm_norm2 + 0.5 * dp_norm2);
            if id2_margin < self.min_id2_margin { self.min_id2_margin = id2_margin; }
            self.sum_dr2[k] += dr2;
            self.sum_cut[k] += cut_t;
            if r_norm > self.max_r_norm { self.max_r_norm = r_norm; }
            self.u[self.parent[k]] += v_exec;
        }
    }

    fn snapshot_ratios(&mut self) -> f64 {
        let mut max_ratio = 0.0f64;
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut r2 = 0.0;
            let mut rl2 = 0.0;
            for i in a..b {
                r2 += self.r[i] * self.r[i];
                rl2 += self.last[i] * self.last[i];
            }
            let nocut = 0.5 * self.sum_dr2[k] + 0.5 * rl2;
            let ratio = if nocut > 0.0 { r2 / nocut } else { 0.0 };
            self.ratio_snap[k] = ratio;
            if ratio > max_ratio { max_ratio = ratio; }
        }
        max_ratio
    }

    // Returns (max_cut, max_raw_ex, max_resid, final_r, max_ratio, worst_k, worst_r2, worst_nocut, worst_cut, snap_at_worst)
    fn final_metrics(&self) -> (f64, f64, f64, f64, f64, usize, f64, f64, f64, f64) {
        let mut max_cut = f64::NEG_INFINITY;
        let mut max_raw_ex = f64::NEG_INFINITY;
        let mut max_resid = 0.0f64;
        let mut final_r = 0.0f64;
        let mut max_ratio = 0.0f64;
        let mut worst_k = 0usize;
        let mut worst_r2 = 0.0f64;
        let mut worst_nocut = 0.0f64;
        let mut worst_cut = 0.0f64;
        let mut snap_at_worst = 0.0f64;
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut r2 = 0.0;
            let mut rl2 = 0.0;
            for i in a..b {
                r2 += self.r[i] * self.r[i];
                rl2 += self.last[i] * self.last[i];
            }
            let rn = r2.sqrt();
            if rn > final_r { final_r = rn; }
            let nocut = 0.5 * self.sum_dr2[k] + 0.5 * rl2;
            let resid = (r2 - (nocut + self.sum_cut[k])).abs();
            if resid > max_resid { max_resid = resid; }
            let raw_ex = r2 - nocut;
            if raw_ex > max_raw_ex { max_raw_ex = raw_ex; }
            if self.sum_cut[k] > max_cut { max_cut = self.sum_cut[k]; }
            let ratio = if nocut > 0.0 { r2 / nocut } else { 0.0 };
            if ratio >= max_ratio {
                max_ratio = ratio;
                worst_k = k;
                worst_r2 = r2;
                worst_nocut = nocut;
                worst_cut = self.sum_cut[k];
                snap_at_worst = self.ratio_snap[k];
            }
        }
        if max_cut == f64::NEG_INFINITY { max_cut = 0.0; }
        if max_raw_ex == f64::NEG_INFINITY { max_raw_ex = 0.0; }
        (max_cut, max_raw_ex, max_resid, final_r, max_ratio, worst_k, worst_r2, worst_nocut, worst_cut, snap_at_worst)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: th11_gapb.exe JOBS.txt");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let mut w = text.split_whitespace();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    while let Some(name) = w.next() {
        let snap_pass = w.next().unwrap().parse::<u64>().unwrap();
        let passes = w.next().unwrap().parse::<u64>().unwrap();
        let range = w.next().unwrap().parse::<f64>().unwrap();
        let size = w.next().unwrap().parse::<f64>().unwrap();
        let exec_eps = w.next().unwrap().parse::<f64>().unwrap();
        let _seed_tag = w.next().unwrap();
        let mut f = || w.next().unwrap().parse::<f64>().unwrap();

        let mut z: Vec<Side> = Vec::with_capacity(2);
        for _ in 0..2 {
            let m = f() as usize;
            let n = f() as usize;
            let mut v = || (0..m).map(|_| f() as usize).collect::<Vec<_>>();
            let (parent, start, count) = (v(), v(), v());
            z.push(Side::new(m, n, parent, start, count));
        }

        let nnz = f() as usize;
        let e: Vec<(usize, usize, f64)> = (0..nnz).map(|_| (f() as usize, f() as usize, f())).collect();
        for p in 0..2 {
            let mut ep: Vec<_> = e.iter().map(|&(i, j, v)| if p == 0 { (i, j, v) } else { (j, i, -v) }).collect();
            ep.sort_by_key(|&(i, j, _)| (i, j));
            for &(i, j, v) in &ep {
                let k = z[p].cols.len() as u32;
                if z[p].rows[i].1 == 0 { z[p].rows[i].0 = k; }
                z[p].rows[i].1 = k + 1;
                z[p].cols.push(j as u32);
                z[p].vals.push(v);
            }
        }
        // Skip come edges (not needed for Gap b)
        for _p in 0..2 {
            let cnnz = f() as usize;
            for _ in 0..cnnz {
                let _ = f(); let _ = f(); let _ = f();
            }
        }
        // Skip optional trailing trace list emitted by R8.format_job
        let n_trace = f() as usize;
        for _ in 0..n_trace {
            let _ = f();
        }

        let t0 = Instant::now();
        let mut z1 = z.pop().unwrap();
        let mut z0 = z.pop().unwrap();
        let mut e_final = 0.0f64;
        let mut e_avg_final = 0.0f64;
        let mut nan_flag = false;
        let mut max_ratio_snap = 0.0f64;

        z0.play(exec_eps);
        z1.play(exec_eps);
        z1.gradient(&z0.x);
        let mut half = 0.0f64;

        for t in 1..=passes + 1 {
            for i in 0..z1.n { z1.sum[i] += t as f64 * z1.g[i]; }
            z0.gradient(&z1.x);
            if t > 1 {
                let g0 = std::mem::take(&mut z0.g);
                let gap = half + z0.best(&g0, exec_eps);
                z0.g = g0;
                if !gap.is_finite() {
                    nan_flag = true;
                    e_final = gap;
                    break;
                }
                e_final = gap / range;
            }
            if t > passes { break; }

            for i in 0..z0.n { z0.sum[i] += t as f64 * z0.g[i]; }
            if t == passes {
                let (g0, g1) = (std::mem::take(&mut z0.sum), std::mem::take(&mut z1.sum));
                let both = z0.best(&g0, exec_eps) + z1.best(&g1, exec_eps);
                e_avg_final = (both / (0.5 * t as f64 * (t as f64 + 1.0))) / range;
                z0.sum = g0;
                z1.sum = g1;
            }

            z0.learn();
            z0.play(exec_eps);
            z0.update_gap_a(range, t);

            z1.gradient(&z0.x);
            let g1 = std::mem::take(&mut z1.g);
            half = z1.best(&g1, exec_eps);
            z1.g = g1;
            z1.learn();
            z1.play(exec_eps);
            z1.update_gap_a(range, t);

            if t == snap_pass {
                max_ratio_snap = z0.snapshot_ratios().max(z1.snapshot_ratios());
            }
        }

        let wall_s = t0.elapsed().as_secs_f64();
        let m0 = z0.final_metrics();
        let m1 = z1.final_metrics();
        let max_cut = m0.0.max(m1.0);
        let max_raw_ex = m0.1.max(m1.1);
        let max_resid = m0.2.max(m1.2);
        let final_r = m0.3.max(m1.3);
        let (worst_p, wm) = if m0.4 >= m1.4 { (0usize, m0) } else { (1usize, m1) };
        let max_ratio_final = wm.4;
        let worst_k = wm.5;
        let worst_r2 = wm.6;
        let worst_nocut = wm.7;
        let worst_cut = wm.8;
        let snap_at_worst = wm.9;
        let growth_max = if max_ratio_snap > 0.0 { max_ratio_final / max_ratio_snap } else { 0.0 };
        let growth_same = if snap_at_worst > 0.0 { max_ratio_final / snap_at_worst } else { 0.0 };
        let max_r = z0.max_r_norm.max(z1.max_r_norm);
        let max_phi_drop = z0.max_phi_drop.max(z1.max_phi_drop);
        let min_id2 = z0.min_id2_margin.min(z1.min_id2_margin);
        let min_id2_out = if min_id2.is_finite() { min_id2 } else { 0.0 };
        let max_w = z0.max_w_ratio.max(z1.max_w_ratio);
        let max_wl = z0.max_w_ratio_large.max(z1.max_w_ratio_large);

        writeln!(
            out,
            "JOB {name} {snap_pass} {passes} {range:.16e} {size:.16e} {exec_eps:.16e} \
             {e_final:.9e} {e_avg_final:.9e} {max_r:.9e} {final_r:.9e} \
             {max_cut:.9e} {max_raw_ex:.9e} {max_resid:.9e} \
             {max_ratio_snap:.9e} {max_ratio_final:.9e} {snap_at_worst:.9e} {growth_max:.9e} {growth_same:.9e} \
             {worst_p} {worst_k} {worst_r2:.9e} {worst_nocut:.9e} {worst_cut:.9e} \
             {max_phi_drop:.9e} {min_id2_out:.9e} {max_w:.9e} {max_wl:.9e} {} {wall_s:.6}",
            if nan_flag { 1 } else { 0 },
        ).unwrap();
    }
    out.flush().unwrap();
}
