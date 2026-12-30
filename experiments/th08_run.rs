// Topic T8: Un-discounted alternating half-prediction (PCFR+, theta=0.5, floor=true, gamma=1)
// with oscillatory regret-sum brake arms, execution-tremble mode, and Gap (a)/(b) diagnostics.
//
// Compile (via th_slot.py):
//   rustc +1.100.1 --edition 2021 -C opt-level=3 -C target-cpu=native th08_run.rs -o F:/claude-hdd-scratch/theory/T08/th08_run.exe
//
// Run:
//   th08_run.exe JOBS.txt
//
// Output (stdout, one line per job):
//   JOB name arm passes range size eps t_solve solved e_final e_avg_final e_max_tail flips_last10p
//       brake_triggers hit_cap max_sym_diff max_streak
//       max_w_ratio max_w_ratio_large max_S_ratio max_cut_term gap_b_resid gap_b_raw_ex
//       max_R final_R max_phi_drop min_id2_margin nan_flag wall_s
//
// Job text format (whitespace-separated):
//   name arm passes range size exec_eps seed_tag
//   [for p in 0,1]: m n parent[m] start[m] count[m]
//   nnz [i j v]...
//   [for p in 0,1]: come_nnz [info_idx other_seq prob]...
//   n_trace (0 or more passes at which to emit TRACE lines)
use std::io::Write;
use std::time::Instant;

const THETA: f64 = 0.5;
const DUST_SCALE: f64 = 1e-12;
const M_THRESH_SCALE: f64 = 1e-10;
const CAP_SCALE: f64 = 1e6;
const SOLVE_TOL: f64 = 1e-10;

#[derive(Clone, Copy)]
struct ArmCfg {
    alpha: f64,
    k_on: u64,
    scale_m: bool,
    kick_pass: u64,
    kick_factor: f64,
    global_brake: bool,
}

fn parse_arm(name: &str) -> ArmCfg {
    match name {
        "H-plain" | "H-tremble" => ArmCfg { alpha: 0.0, k_on: u64::MAX, scale_m: true, kick_pass: 0, kick_factor: 1.0, global_brake: false },
        "H-brake" => ArmCfg { alpha: 0.02, k_on: 10, scale_m: true, kick_pass: 0, kick_factor: 1.0, global_brake: false },
        "H-brake-R" => ArmCfg { alpha: 0.02, k_on: 10, scale_m: false, kick_pass: 0, kick_factor: 1.0, global_brake: false },
        "H-brake-mild" => ArmCfg { alpha: 0.005, k_on: 20, scale_m: true, kick_pass: 0, kick_factor: 1.0, global_brake: false },
        "H-brake-global" => ArmCfg { alpha: 0.02, k_on: 10, scale_m: true, kick_pass: 0, kick_factor: 1.0, global_brake: true },
        "H-kick" => ArmCfg { alpha: 0.0, k_on: u64::MAX, scale_m: true, kick_pass: 30_000, kick_factor: 2.0, global_brake: false },
        other => panic!("unknown arm: {other}"),
    }
}

struct Side {
    m: usize,
    n: usize,
    parent: Vec<usize>,
    start: Vec<usize>,
    count: Vec<usize>,
    rows: Vec<(u32, u32)>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    come_rows: Vec<(u32, u32)>,
    come_cols: Vec<u32>,
    come_vals: Vec<f64>,
    r: Vec<f64>,
    last: Vec<f64>,
    prev_last: Vec<f64>,
    raw_s: Vec<f64>,
    s: Vec<f64>,       // executed strategy (== raw_s when exec_eps == 0)
    x: Vec<f64>,       // executed plan
    g: Vec<f64>,
    sum: Vec<f64>,
    u: Vec<f64>,
    reach: Vec<f64>,
    s_tot: Vec<f64>,   // S_{t, I} = sum [R + 0.5*m]+
    prev_s_tot: Vec<f64>,
    prev_w: Vec<f64>,  // x_parent / S_{t-1, I}
    streak: Vec<u64>,
    capped: Vec<bool>,
    // Gap (a)/(b) & Identity diagnostics
    d_prev: Vec<f64>,
    phi_prev: Vec<f64>,
    sum_dr2: Vec<f64>,
    sum_cut: Vec<f64>,
    r_prev_save: Vec<f64>,
    any_flip: bool,
    brake_triggers: u64,
    hit_cap: bool,
    max_sym_diff: f64,
    max_streak: u64,
    max_w_ratio: f64,
    max_w_ratio_large: f64,
    max_s_ratio: f64,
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
            come_rows: vec![(0, 0); m], come_cols: vec![], come_vals: vec![],
            r: o(), last: o(), prev_last: o(), raw_s: o(), s: o(), x: o(), g: o(), sum: o(), u: o(),
            reach: om(), s_tot: om(), prev_s_tot: om(), prev_w: om(), streak: vec![0; m], capped: vec![false; m],
            d_prev: o(), phi_prev: om(), sum_dr2: om(), sum_cut: om(), r_prev_save: o(),
            any_flip: false, brake_triggers: 0, hit_cap: false, max_sym_diff: 0.0, max_streak: 0,
            max_w_ratio: 1.0, max_w_ratio_large: 1.0, max_s_ratio: 1.0,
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
        if range <= 0.0 {
            return;
        }
        for k in 0..self.m {
            let s_cur = self.s_tot[k];
            let s_old = self.prev_s_tot[k];
            let w_cur = if s_cur > 0.0 { self.x[self.parent[k]] / s_cur } else { 0.0 };
            let w_old = self.prev_w[k];
            if t >= 2 && s_old > 1e-15 * range && s_cur > 1e-15 * range && w_old > 1e-30 {
                let sr = s_old / s_cur;
                if sr > self.max_s_ratio {
                    self.max_s_ratio = sr;
                }
                let wr = w_cur / w_old;
                if wr > self.max_w_ratio {
                    self.max_w_ratio = wr;
                }
                let n_i = self.count[k] as f64;
                if self.phi_prev[k] > 0.0 && self.phi_prev[k].sqrt() >= 10.0 * n_i * range {
                    if wr > self.max_w_ratio_large {
                        self.max_w_ratio_large = wr;
                    }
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

    fn compute_reach(&mut self, other: &[f64]) {
        for (k, &(a, b)) in self.come_rows.iter().enumerate() {
            let mut t = 0.0;
            for j in a as usize..b as usize {
                t += self.come_vals[j] * other[self.come_cols[j] as usize];
            }
            self.reach[k] = t;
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

    fn learn_and_brake(&mut self, range: f64, exec_eps: f64, arm: ArmCfg, t: u64) {
        let cap = CAP_SCALE * range;
        self.u.copy_from_slice(&self.g);
        self.any_flip = false;
        let check_id = arm.alpha == 0.0 && arm.kick_pass == 0;
        for k in (0..self.m).rev() {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut v_exec = 0.0;
            let mut v_raw = 0.0;
            for i in a..b {
                v_exec += self.s[i] * self.u[i];
                v_raw += self.raw_s[i] * self.u[i];
            }
            let dust = DUST_SCALE * self.reach[k] * range;
            let m_thr = M_THRESH_SCALE * self.reach[k] * range;
            let mut crossed_any = false;
            let mut trigger_flip = false;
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
                if check_id {
                    let c = new_r - (old_r + d); // >= 0
                    let e = (-(old_r + THETA * old_m)).max(0.0);
                    let dr = d - old_m;
                    dr2 += dr * dr;
                    cut_t += -2.0 * e * d - c * c;
                    let dp = delta.max(0.0);
                    d_norm2 += delta * delta;
                    dm_norm2 += self.d_prev[i] * self.d_prev[i];
                    dp_norm2 += dp * dp;
                    s_g += (new_r + THETA * d).max(0.0) * d;
                }
                self.d_prev[i] = delta;
                self.prev_last[i] = old_m;
                self.last[i] = d;
                self.r[i] = new_r;
                r_norm2 += new_r * new_r;
                let crossed = (old_r > dust) != (new_r > dust);
                if crossed {
                    crossed_any = true;
                    if d.abs() > m_thr && d * old_m < 0.0 {
                        trigger_flip = true;
                    }
                }
            }
            if crossed_any {
                self.any_flip = true;
            }
            let r_norm = r_norm2.sqrt();
            if check_id {
                let phi = r_norm2 - 0.5 * d_norm2;
                let drop = self.phi_prev[k] - phi;
                if drop > self.max_phi_drop {
                    self.max_phi_drop = drop;
                }
                self.phi_prev[k] = phi;
                let id2_margin = s_g - (0.75 * d_norm2 - 0.25 * dm_norm2 + 0.5 * dp_norm2);
                if id2_margin < self.min_id2_margin {
                    self.min_id2_margin = id2_margin;
                }
                self.sum_dr2[k] += dr2;
                self.sum_cut[k] += cut_t;
            } else {
                self.phi_prev[k] = r_norm2 - 0.5 * d_norm2;
            }
            if r_norm > self.max_r_norm {
                self.max_r_norm = r_norm;
            }

            // Oscillatory brake streak update
            if trigger_flip {
                self.streak[k] += 1;
                if self.streak[k] > self.max_streak {
                    self.max_streak = self.streak[k];
                }
            } else {
                self.streak[k] = 0;
            }

            // Apply scaling if per-place H-brake* armed (streak >= k_on) or H-kick at kick_pass
            let do_brake = arm.alpha > 0.0 && !arm.global_brake && self.streak[k] >= arm.k_on && !self.capped[k];
            let do_kick = arm.kick_pass > 0 && t == arm.kick_pass && !self.capped[k];
            if (do_brake || do_kick) && r_norm > 0.0 {
                let wanted = if do_kick { arm.kick_factor } else { 1.0 + arm.alpha };
                let f = wanted.min(cap / r_norm);
                if r_norm >= cap * (1.0 - 1e-12) || f <= 1.0 + 1e-15 {
                    self.capped[k] = true;
                    self.hit_cap = true;
                } else {
                    // Check sigma invariance before scaling (for cap-clip symmetry verification)
                    let mut tot_b = 0.0;
                    for i in a..b { tot_b += (self.r[i] + THETA * self.last[i]).max(0.0); }
                    for i in a..b {
                        self.r_prev_save[i] = if tot_b > 0.0 { (self.r[i] + THETA * self.last[i]).max(0.0) / tot_b } else { 1.0 / (b - a) as f64 };
                    }
                    for i in a..b {
                        self.r[i] *= f;
                        if arm.scale_m {
                            self.last[i] *= f;
                        }
                    }
                    let mut tot_a = 0.0;
                    for i in a..b { tot_a += (self.r[i] + THETA * self.last[i]).max(0.0); }
                    for i in a..b {
                        let sig_a = if tot_a > 0.0 { (self.r[i] + THETA * self.last[i]).max(0.0) / tot_a } else { 1.0 / (b - a) as f64 };
                        let diff = (sig_a - self.r_prev_save[i]).abs();
                        if diff > self.max_sym_diff {
                            self.max_sym_diff = diff;
                        }
                    }
                    if do_brake {
                        self.brake_triggers += 1;
                    }
                    if f < wanted - 1e-15 || r_norm * f >= cap * (1.0 - 1e-12) {
                        self.capped[k] = true;
                        self.hit_cap = true;
                    }
                }
            }

            let _ = exec_eps;
            self.u[self.parent[k]] += v_exec;
        }
    }

    fn max_place_norm(&self) -> f64 {
        let mut top = 0.0f64;
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut r2 = 0.0;
            for i in a..b { r2 += self.r[i] * self.r[i]; }
            let rn = r2.sqrt();
            if rn > top { top = rn; }
        }
        top
    }

    fn scale_all_places(&mut self, f: f64) {
        for k in 0..self.m {
            let (a, b) = (self.start[k], self.start[k] + self.count[k]);
            let mut tot_b = 0.0;
            for i in a..b { tot_b += (self.r[i] + THETA * self.last[i]).max(0.0); }
            for i in a..b {
                self.r_prev_save[i] = if tot_b > 0.0 {
                    (self.r[i] + THETA * self.last[i]).max(0.0) / tot_b
                } else {
                    1.0 / (b - a) as f64
                };
            }
            let mut r2 = 0.0;
            for i in a..b {
                self.r[i] *= f;
                self.last[i] *= f;
                r2 += self.r[i] * self.r[i];
            }
            let rn = r2.sqrt();
            if rn > self.max_r_norm { self.max_r_norm = rn; }
            let mut tot_a = 0.0;
            for i in a..b { tot_a += (self.r[i] + THETA * self.last[i]).max(0.0); }
            for i in a..b {
                let sig_a = if tot_a > 0.0 {
                    (self.r[i] + THETA * self.last[i]).max(0.0) / tot_a
                } else {
                    1.0 / (b - a) as f64
                };
                let diff = (sig_a - self.r_prev_save[i]).abs();
                if diff > self.max_sym_diff { self.max_sym_diff = diff; }
            }
        }
    }

    fn gap_b_metrics(&self) -> (f64, f64, f64, f64) {
        let mut max_cut = f64::NEG_INFINITY;
        let mut max_resid = 0.0f64;
        let mut max_raw_ex = f64::NEG_INFINITY;
        let mut final_r = 0.0f64;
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
        }
        if max_cut == f64::NEG_INFINITY { max_cut = 0.0; }
        if max_raw_ex == f64::NEG_INFINITY { max_raw_ex = 0.0; }
        (max_cut, max_resid, max_raw_ex, final_r)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: th08_run.exe JOBS.txt");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let mut w = text.split_whitespace();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    while let Some(name) = w.next() {
        let arm_name = w.next().unwrap();
        let arm = parse_arm(arm_name);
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

        for p in 0..2 {
            let cnnz = f() as usize;
            let mut ce: Vec<(usize, usize, f64)> = (0..cnnz).map(|_| (f() as usize, f() as usize, f())).collect();
            ce.sort_by_key(|&(i, j, _)| (i, j));
            for &(i, j, v) in &ce {
                let k = z[p].come_cols.len() as u32;
                if z[p].come_rows[i].1 == 0 { z[p].come_rows[i].0 = k; }
                z[p].come_rows[i].1 = k + 1;
                z[p].come_cols.push(j as u32);
                z[p].come_vals.push(v);
            }
        }

        let n_trace = f() as usize;
        let traces: Vec<u64> = (0..n_trace).map(|_| f() as u64).collect();
        let mut tr_idx = 0usize;

        let t0 = Instant::now();
        let mut z1 = z.pop().unwrap();
        let mut z0 = z.pop().unwrap();

        let tol_abs = SOLVE_TOL * range;
        let last10_start = passes - (passes / 10).max(1);
        let mut t_solve: i64 = -1; // first pass after which e_last <= tol_abs forever through passes
        let mut e_final = 0.0f64;
        let mut e_avg_final = 0.0f64;
        let mut e_max_tail = 0.0f64;
        let mut flips_last10p = 0u64;
        let mut nan_flag = false;

        z0.play(exec_eps);
        z1.play(exec_eps);
        z1.gradient(&z0.x);
        z1.compute_reach(&z0.x);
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
                    t_solve = -1;
                    break;
                }
                let e_rel = gap / range;
                let pass_done = t - 1;
                e_final = e_rel;
                if pass_done > last10_start {
                    if e_rel > e_max_tail { e_max_tail = e_rel; }
                }
                if gap <= tol_abs {
                    if t_solve < 0 { t_solve = pass_done as i64; }
                } else {
                    t_solve = -1;
                }
                if tr_idx < traces.len() && pass_done == traces[tr_idx] {
                    let max_r = z0.r.iter().chain(z1.r.iter()).fold(0.0f64, |a, &b| a.max(b));
                    writeln!(out, "TRACE {name} {arm_name} {pass_done} {e_rel:.9e} {max_r:.9e}").unwrap();
                    tr_idx += 1;
                }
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

            // Player 0 updates against y_t
            z0.compute_reach(&z1.x);
            z0.learn_and_brake(range, exec_eps, arm, t);
            z0.play(exec_eps);
            z0.update_gap_a(range, t);

            // Player 1 computes error and updates against x_{t+1}
            z1.gradient(&z0.x);
            z1.compute_reach(&z0.x);
            let g1 = std::mem::take(&mut z1.g);
            half = z1.best(&g1, exec_eps);
            z1.g = g1;
            z1.learn_and_brake(range, exec_eps, arm, t);
            z1.play(exec_eps);
            z1.update_gap_a(range, t);

            if arm.global_brake && !z0.hit_cap && !z1.hit_cap {
                let any_ready = z0.streak.iter().any(|&s| s >= arm.k_on) || z1.streak.iter().any(|&s| s >= arm.k_on);
                if any_ready {
                    let cap = CAP_SCALE * range;
                    let max_rn = z0.max_place_norm().max(z1.max_place_norm());
                    if max_rn > 0.0 {
                        let wanted = 1.0 + arm.alpha;
                        let f = wanted.min(cap / max_rn);
                        if max_rn >= cap * (1.0 - 1e-12) || f <= 1.0 + 1e-15 {
                            z0.hit_cap = true;
                            z1.hit_cap = true;
                        } else {
                            z0.scale_all_places(f);
                            z1.scale_all_places(f);
                            z0.brake_triggers += 1;
                            if f < wanted - 1e-15 || max_rn * f >= cap * (1.0 - 1e-12) {
                                z0.hit_cap = true;
                                z1.hit_cap = true;
                            }
                        }
                    }
                }
            }

            if t > last10_start && (z0.any_flip || z1.any_flip) {
                flips_last10p += 1;
            }
        }

        let wall_s = t0.elapsed().as_secs_f64();
        let (mc0, res0, rex0, fr0) = z0.gap_b_metrics();
        let (mc1, res1, rex1, fr1) = z1.gap_b_metrics();
        let max_cut = mc0.max(mc1);
        let gap_b_resid = res0.max(res1);
        let gap_b_raw_ex = rex0.max(rex1);
        let final_r = fr0.max(fr1);
        let max_r = z0.max_r_norm.max(z1.max_r_norm);
        let max_w = z0.max_w_ratio.max(z1.max_w_ratio);
        let max_wl = z0.max_w_ratio_large.max(z1.max_w_ratio_large);
        let max_sr = z0.max_s_ratio.max(z1.max_s_ratio);
        let max_phi_drop = z0.max_phi_drop.max(z1.max_phi_drop);
        let min_id2 = z0.min_id2_margin.min(z1.min_id2_margin);
        let min_id2_out = if min_id2.is_finite() { min_id2 } else { 0.0 };
        let triggers = z0.brake_triggers + z1.brake_triggers;
        let hit_cap = z0.hit_cap || z1.hit_cap;
        let max_sym = z0.max_sym_diff.max(z1.max_sym_diff);
        let max_streak = z0.max_streak.max(z1.max_streak);
        let solved = if !nan_flag && t_solve >= 0 && !(hit_cap && e_final > SOLVE_TOL) { 1 } else { 0 };
        let flips_frac = flips_last10p as f64 / (passes - last10_start) as f64;

        writeln!(
            out,
            "JOB {name} {arm_name} {passes} {range:.16e} {size:.16e} {exec_eps:.16e} \
             {t_solve} {solved} {e_final:.9e} {e_avg_final:.9e} {e_max_tail:.9e} {flips_frac:.6} \
             {triggers} {} {max_sym:.9e} {max_streak} \
             {max_w:.9e} {max_wl:.9e} {max_sr:.9e} {max_cut:.9e} {gap_b_resid:.9e} {gap_b_raw_ex:.9e} \
             {max_r:.9e} {final_r:.9e} {max_phi_drop:.9e} {min_id2_out:.9e} {} {wall_s:.6}",
            if hit_cap { 1 } else { 0 },
            if nan_flag { 1 } else { 0 },
        ).unwrap();
    }
    out.flush().unwrap();
}
