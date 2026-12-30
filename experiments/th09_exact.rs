// Standalone exact alternating-player CFR+ / PDCFR+ runner for Theory Batch 2 (T9).
// Computes PASS-BY-PASS event_err/eps (and optional whole-game nash_conv) with zero missed bursts.
//
// Usage:
//   th09_exact.exe <cfr+|pdcfr+> TREE_BIN HORIZON [--deltas 0.25,0.1,0.01,1e-3,1e-4,1e-5]
//                  [--stop-below DELTA] [--print-nc] [--curve-csv PATH] [--max-nc-check]
//
// Prints one compact JSON object to stdout.

use std::env;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::time::Instant;

struct Tree {
    num_nodes: usize,
    num_infosets: usize,
    total_actions: usize,
    event_root: usize,
    eps: f64,
    kind: Vec<i32>,       // 0=term, 1=chance, 2=p0, 3=p1
    first: Vec<usize>,
    count: Vec<usize>,
    infoset: Vec<i32>,    // -1 for non-decision
    child: Vec<usize>,
    value: Vec<f64>,
    event_val: Vec<f64>,
    prob: Vec<f64>,
    owner: Vec<i32>,
    offset: Vec<usize>,
    info_count: Vec<usize>,
    info_nodes: Vec<Vec<usize>>,
    event_info_nodes: Vec<Vec<usize>>,
    in_event: Vec<bool>,
    // Precomputed traversal lists for fast allocation-free best_response
    all_order: Vec<usize>,
    event_order: Vec<usize>,
    all_non_p_by_depth: [Vec<Vec<usize>>; 2],
    all_p_infos_by_depth: [Vec<Vec<usize>>; 2],
    ev_non_p_by_depth: [Vec<Vec<usize>>; 2],
    ev_p_infos_by_depth: [Vec<Vec<usize>>; 2],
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

        // Compute depths and event membership
        let mut node_depth = vec![0usize; num_nodes];
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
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
        let mut max_depth = 0usize;
        for u in 0..num_nodes {
            if node_depth[u] > max_depth {
                max_depth = node_depth[u];
            }
            let id = infoset[u];
            if id >= 0 {
                let i = id as usize;
                info_nodes[i].push(u);
                if in_event[u] {
                    event_info_nodes[i].push(u);
                }
            }
        }
        let all_order: Vec<usize> = (0..num_nodes).collect();
        let event_order: Vec<usize> = (event_root..num_nodes).filter(|&u| in_event[u]).collect();

        let build_levels = |order: &[usize], p: i32| -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
            let mut non_p = vec![Vec::new(); max_depth + 1];
            let mut p_infos = vec![Vec::new(); max_depth + 1];
            let mut seen = vec![false; num_infosets];
            for &u in order.iter().rev() {
                let d = node_depth[u];
                let k = kind[u];
                if k == 1 || (k >= 2 && k != 2 + p) {
                    non_p[d].push(u);
                } else if k == 2 + p {
                    let i = infoset[u] as usize;
                    if !seen[i] {
                        seen[i] = true;
                        p_infos[d].push(i);
                    }
                }
            }
            (non_p, p_infos)
        };
        let (an0, ai0) = build_levels(&all_order, 0);
        let (an1, ai1) = build_levels(&all_order, 1);
        let (en0, ei0) = build_levels(&event_order, 0);
        let (en1, ei1) = build_levels(&event_order, 1);

        Tree {
            num_nodes,
            num_infosets,
            total_actions,
            event_root,
            eps,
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
            in_event,
            all_order,
            event_order,
            all_non_p_by_depth: [an0, an1],
            all_p_infos_by_depth: [ai0, ai1],
            ev_non_p_by_depth: [en0, en1],
            ev_p_infos_by_depth: [ei0, ei1],
        }
    }

    #[inline]
    fn best_response(
        &self,
        p: i32,
        sigma: &[f64],
        event_only: bool,
        reach: &mut [f64],
        br: &mut [f64],
        aval: &mut [f64],
    ) -> f64 {
        let sign = if p == 0 { 1.0 } else { -1.0 };
        let pu = p as usize;
        let root = if event_only { self.event_root } else { 0 };
        let vals = if event_only { &self.event_val } else { &self.value };
        let order = if event_only { &self.event_order } else { &self.all_order };
        let non_p_levels = if event_only { &self.ev_non_p_by_depth[pu] } else { &self.all_non_p_by_depth[pu] };
        let p_info_levels = if event_only { &self.ev_p_infos_by_depth[pu] } else { &self.all_p_infos_by_depth[pu] };

        // Top-down opp+chance reach (pre-filtered order, zero branching on in_event)
        reach[root] = 1.0;
        for &u in order {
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

        // Bottom-up by precomputed depth buckets (no heap allocation, no done_info!)
        for d in (0..non_p_levels.len()).rev() {
            for &u in &non_p_levels[d] {
                let f0 = self.first[u];
                let n0 = self.count[u];
                let mut s = 0.0;
                for e in 0..n0 {
                    s += br[self.child[f0 + e]];
                }
                br[u] = s;
            }
            for &i in &p_info_levels[d] {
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
        br[root]
    }

    fn nash_conv(
        &self,
        sigma: &[f64],
        event_only: bool,
        reach: &mut [f64],
        br: &mut [f64],
        aval: &mut [f64],
    ) -> f64 {
        let b0 = self.best_response(0, sigma, event_only, reach, br, aval);
        let b1 = self.best_response(1, sigma, event_only, reach, br, aval);
        b0 + b1
    }

    // Exact counterfactual regret pass for player p against sigma (uses sigma[opp]).
    // Updates instant[a] for all infosets owned by p, and returns avg_reach[i] (own reach at each infoset of p)
    fn full_pass(
        &self,
        p: i32,
        sigma: &[f64],
        cf_reach: &mut [f64],
        own_reach: &mut [f64],
        ev: &mut [f64],
        instant: &mut [f64],
        info_own: &mut [f64],
    ) {
        let sign = if p == 0 { 1.0 } else { -1.0 };
        cf_reach[0] = 1.0;
        own_reach[0] = 1.0;
        for i in 0..self.num_infosets {
            if self.owner[i] == p {
                let off = self.offset[i];
                let n0 = self.info_count[i];
                for a in 0..n0 {
                    instant[off + a] = 0.0;
                }
                info_own[i] = 0.0;
            }
        }

        // Top-down reach
        for u in 0..self.num_nodes {
            let k = self.kind[u];
            if k == 0 {
                continue;
            }
            let f0 = self.first[u];
            let n0 = self.count[u];
            let cf = cf_reach[u];
            let ow = own_reach[u];
            if k == 1 {
                for e in 0..n0 {
                    let c = self.child[f0 + e];
                    cf_reach[c] = cf * self.prob[f0 + e];
                    own_reach[c] = ow;
                }
            } else if k == 2 + p {
                let i = self.infoset[u] as usize;
                let off = self.offset[i];
                info_own[i] = ow;
                for e in 0..n0 {
                    let c = self.child[f0 + e];
                    cf_reach[c] = cf;
                    own_reach[c] = ow * sigma[off + e];
                }
            } else {
                let i = self.infoset[u] as usize;
                let off = self.offset[i];
                for e in 0..n0 {
                    let c = self.child[f0 + e];
                    cf_reach[c] = cf * sigma[off + e];
                    own_reach[c] = ow;
                }
            }
        }

        // Bottom-up values and regrets (nodes in reverse index order works since BFS/DFS assigns parent < child)
        // Use reverse index order after verifying parent < child? Safer: check with depth loop!
        for u in (0..self.num_nodes).rev() {
            let k = self.kind[u];
            if k == 0 {
                ev[u] = sign * self.value[u];
                continue;
            }
            let f0 = self.first[u];
            let n0 = self.count[u];
            if k == 1 {
                let mut v = 0.0;
                for e in 0..n0 {
                    v += self.prob[f0 + e] * ev[self.child[f0 + e]];
                }
                ev[u] = v;
            } else {
                let i = self.infoset[u] as usize;
                let off = self.offset[i];
                let mut v = 0.0;
                for e in 0..n0 {
                    v += sigma[off + e] * ev[self.child[f0 + e]];
                }
                ev[u] = v;
                if k == 2 + p {
                    let cf = cf_reach[u];
                    for e in 0..n0 {
                        instant[off + e] += cf * (ev[self.child[f0 + e]] - v);
                    }
                }
            }
        }
    }
}

fn update_sigma_player(tree: &Tree, p: i32, r: &[f64], m: &[f64], theta: f64, sigma: &mut [f64]) {
    for i in 0..tree.num_infosets {
        if tree.owner[i] != p {
            continue;
        }
        let off = tree.offset[i];
        let n0 = tree.info_count[i];
        let mut s = 0.0;
        for a in 0..n0 {
            let v = r[off + a] + theta * m[off + a];
            if v > 0.0 {
                sigma[off + a] = v;
                s += v;
            } else {
                sigma[off + a] = 0.0;
            }
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for a in 0..n0 {
                sigma[off + a] *= inv;
            }
        } else {
            let u = 1.0 / n0 as f64;
            for a in 0..n0 {
                sigma[off + a] = u;
            }
        }
    }
}

fn normalize_avg(tree: &Tree, xsum: &[f64], out: &mut [f64]) {
    for i in 0..tree.num_infosets {
        let off = tree.offset[i];
        let n0 = tree.info_count[i];
        let mut s = 0.0;
        for a in 0..n0 {
            s += xsum[off + a];
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for a in 0..n0 {
                out[off + a] = xsum[off + a] * inv;
            }
        } else {
            let u = 1.0 / n0 as f64;
            for a in 0..n0 {
                out[off + a] = u;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: th09_exact <cfr+|pdcfr+> TREE_BIN HORIZON [--deltas ...] [--stop-below X] [--print-nc] [--curve-csv PATH]");
        std::process::exit(2);
    }
    let rule_name = &args[1];
    let tree_path = &args[2];
    let horizon: usize = args[3].parse().expect("horizon");

    let (alpha, theta, gamma): (Option<f64>, f64, f64) = match rule_name.as_str() {
        "cfr+" | "plus" => (None, 0.0, 1.0),
        "pdcfr+" => (Some(2.3), 1.0, 5.0),
        _ => panic!("Unknown rule: {}", rule_name),
    };

    let mut deltas = vec![0.25, 0.1, 0.01, 1e-3, 1e-4, 1e-5];
    let mut stop_below: Option<f64> = None;
    let mut print_nc = false;
    let mut curve_csv: Option<String> = None;
    let mut idx = 4;
    while idx < args.len() {
        match args[idx].as_str() {
            "--deltas" => {
                deltas = args[idx + 1].split(',').map(|s| s.parse().unwrap()).collect();
                idx += 2;
            }
            "--stop-below" => {
                stop_below = Some(args[idx + 1].parse().unwrap());
                idx += 2;
            }
            "--print-nc" => {
                print_nc = true;
                idx += 1;
            }
            "--curve-csv" => {
                curve_csv = Some(args[idx + 1].clone());
                idx += 2;
            }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t0 = Instant::now();
    let tree = Tree::load(tree_path);
    // Verify parent < child invariant for reverse-order traversal in full_pass
    for u in 0..tree.num_nodes {
        let f0 = tree.first[u];
        for e in 0..tree.count[u] {
            assert!(tree.child[f0 + e] > u, "node ordering violates parent < child");
        }
    }

    let na = tree.total_actions;
    let ni = tree.num_infosets;
    let nn = tree.num_nodes;
    let max_act = *tree.info_count.iter().max().unwrap_or(&2);

    let mut r = vec![0.0f64; na];
    let mut m = vec![0.0f64; na];
    let mut xsum = vec![0.0f64; na];
    let mut sigma = vec![0.0f64; na];
    let mut met = vec![0.0f64; na];
    let mut sigma_next = vec![0.0f64; na];
    let mut sigma_avg = vec![0.0f64; na];
    let mut r_disc = vec![0.0f64; na];
    let mut instant = vec![0.0f64; na];
    let mut info_own = vec![0.0f64; ni];

    let mut cf_reach = vec![0.0f64; nn];
    let mut own_reach = vec![0.0f64; nn];
    let mut ev = vec![0.0f64; nn];
    let mut br_reach = vec![0.0f64; nn];
    let mut br_val = vec![0.0f64; nn];
    let mut aval = vec![0.0f64; max_act];

    let nd = deltas.len();
    let mut last_above_avg = vec![0usize; nd];
    let mut last_above_last = vec![0usize; nd];
    let mut first_below_avg = vec![0usize; nd];
    let mut first_below_last = vec![0usize; nd];
    let mut cur_ev_avg = f64::NAN;
    let mut cur_ev_last = f64::NAN;
    let mut prev_ev_last = f64::NAN;
    let mut seen_below_01 = false;
    let mut max_burst_last = 0.0f64;
    let mut max_burst_step = 0usize;
    let mut steps_done = 0usize;
    let mut sums_at_1e4: Option<Vec<f64>> = None;

    let mut csv_writer = curve_csv.map(|p| {
        let mut w = BufWriter::new(File::create(p).expect("create curve csv"));
        writeln!(w, "step,ev_avg,ev_last,nc_avg,nc_last").unwrap();
        w
    });

    for t in 1..=horizon {
        // begin() matching th_games.py: discount r by d(t-1) if t > 1
        if t > 1 {
            if let Some(a) = alpha {
                let d = {
                    let w = ((t - 1) as f64).powf(a);
                    w / (w + 1.0)
                };
                for x in r.iter_mut() {
                    *x *= d;
                }
            }
        }
        update_sigma_player(&tree, 0, &r, &m, theta, &mut sigma);
        update_sigma_player(&tree, 1, &r, &m, theta, &mut sigma);
        met.copy_from_slice(&sigma);

        let wt = (t as f64).powf(gamma);
        for p in 0..2i32 {
            tree.full_pass(p, &met, &mut cf_reach, &mut own_reach, &mut ev, &mut instant, &mut info_own);
            for i in 0..ni {
                if tree.owner[i] != p {
                    continue;
                }
                let off = tree.offset[i];
                let n0 = tree.info_count[i];
                let w_reach = wt * info_own[i];
                for a in 0..n0 {
                    let new_r = r[off + a] + instant[off + a];
                    r[off + a] = if new_r > 0.0 { new_r } else { 0.0 };
                    m[off + a] = instant[off + a];
                    xsum[off + a] += w_reach * sigma[off + a];
                }
            }
            // Sequential: player 1 sees player 0's updated strategy (before next discount)
            if p == 0 {
                update_sigma_player(&tree, 0, &r, &m, theta, &mut met);
            }
        }

        // Next iterate (matches th_games.py current() and lab-edf5768.exe nash_conv_last)
        if let Some(a) = alpha {
            let d = {
                let w = (t as f64).powf(a);
                w / (w + 1.0)
            };
            for j in 0..na {
                r_disc[j] = r[j] * d;
            }
            update_sigma_player(&tree, 0, &r_disc, &m, theta, &mut sigma_next);
            update_sigma_player(&tree, 1, &r_disc, &m, theta, &mut sigma_next);
        } else {
            update_sigma_player(&tree, 0, &r, &m, theta, &mut sigma_next);
            update_sigma_player(&tree, 1, &r, &m, theta, &mut sigma_next);
        }
        normalize_avg(&tree, &xsum, &mut sigma_avg);

        cur_ev_avg = tree.nash_conv(&sigma_avg, true, &mut br_reach, &mut br_val, &mut aval);
        cur_ev_last = tree.nash_conv(&sigma_next, true, &mut br_reach, &mut br_val, &mut aval);

        if let Some(ref mut w) = csv_writer {
            let nca = tree.nash_conv(&sigma_avg, false, &mut br_reach, &mut br_val, &mut aval);
            let ncl = tree.nash_conv(&sigma_next, false, &mut br_reach, &mut br_val, &mut aval);
            writeln!(w, "{},{:.15e},{:.15e},{:.15e},{:.15e}", t, cur_ev_avg, cur_ev_last, nca, ncl).unwrap();
        }

        for k in 0..nd {
            let dl = deltas[k];
            if cur_ev_avg >= dl {
                last_above_avg[k] = t;
            } else if first_below_avg[k] == 0 {
                first_below_avg[k] = t;
            }
            if cur_ev_last >= dl {
                last_above_last[k] = t;
            } else if first_below_last[k] == 0 {
                first_below_last[k] = t;
            }
        }
        if cur_ev_last < 0.01 {
            seen_below_01 = true;
        }
        if seen_below_01 && prev_ev_last.is_finite() {
            let jump = cur_ev_last - prev_ev_last;
            if jump > max_burst_last {
                max_burst_last = jump;
                max_burst_step = t;
            }
        }
        if sums_at_1e4.is_none() && cur_ev_last < 1e-4 {
            let mut svec = Vec::with_capacity(ni);
            for i in 0..ni {
                let off = tree.offset[i];
                let n0 = tree.info_count[i];
                let src = if alpha.is_some() { &r_disc } else { &r };
                let s: f64 = (0..n0).map(|a| (src[off + a] + theta * m[off + a]).max(0.0)).sum();
                svec.push(s);
            }
            sums_at_1e4 = Some(svec);
        }
        prev_ev_last = cur_ev_last;
        steps_done = t;

        if let Some(sb) = stop_below {
            if cur_ev_avg < sb && cur_ev_last < sb && t >= 10 {
                break;
            }
        }
    }

    let final_nc_avg = if print_nc {
        tree.nash_conv(&sigma_avg, false, &mut br_reach, &mut br_val, &mut aval)
    } else {
        f64::NAN
    };
    let final_nc_last = if print_nc {
        tree.nash_conv(&sigma_next, false, &mut br_reach, &mut br_val, &mut aval)
    } else {
        f64::NAN
    };
    let final_sums: Vec<f64> = (0..ni)
        .map(|i| {
            let off = tree.offset[i];
            let n0 = tree.info_count[i];
            let src = if alpha.is_some() { &r_disc } else { &r };
            (0..n0).map(|a| (src[off + a] + theta * m[off + a]).max(0.0)).sum()
        })
        .collect();

    let mut fmt_wa = String::new();
    let mut fmt_wl = String::new();
    let mut fmt_fa = String::new();
    let mut fmt_fl = String::new();
    let mut fmt_ca = String::new();
    let mut fmt_cl = String::new();
    for k in 0..nd {
        if k > 0 {
            fmt_wa.push(',');
            fmt_wl.push(',');
            fmt_fa.push(',');
            fmt_fl.push(',');
            fmt_ca.push(',');
            fmt_cl.push(',');
        }
        let ca = last_above_avg[k] == steps_done && cur_ev_avg >= deltas[k];
        let cl = last_above_last[k] == steps_done && cur_ev_last >= deltas[k];
        fmt_wa.push_str(&format!("{}", last_above_avg[k] + 1));
        fmt_wl.push_str(&format!("{}", last_above_last[k] + 1));
        fmt_fa.push_str(&format!("{}", first_below_avg[k]));
        fmt_fl.push_str(&format!("{}", first_below_last[k]));
        fmt_ca.push_str(if ca { "true" } else { "false" });
        fmt_cl.push_str(if cl { "true" } else { "false" });
    }
    let fmt_deltas = deltas.iter().map(|d| format!("{:e}", d)).collect::<Vec<_>>().join(",");
    let fmt_sums = final_sums.iter().map(|s| format!("{:.6e}", s)).collect::<Vec<_>>().join(",");
    let fmt_sums1e4 = match sums_at_1e4 {
        Some(v) => v.iter().map(|s| format!("{:.6e}", s)).collect::<Vec<_>>().join(","),
        None => String::new(),
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{{\"rule\":\"{}\",\"eps\":{:e},\"steps\":{},\"horizon\":{},\"deltas\":[{}],\"wait_avg\":[{}],\"wait_last\":[{}],\"cens_avg\":[{}],\"cens_last\":[{}],\"first_avg\":[{}],\"first_last\":[{}],\"final_ev_avg\":{:.12e},\"final_ev_last\":{:.12e},\"final_nc_avg\":{},\"final_nc_last\":{},\"max_burst_last\":{:.6e},\"max_burst_step\":{},\"sums_final\":[{}],\"sums_1e4\":[{}],\"elapsed_ms\":{:.2}}}",
        rule_name,
        tree.eps,
        steps_done,
        horizon,
        fmt_deltas,
        fmt_wa,
        fmt_wl,
        fmt_ca,
        fmt_cl,
        fmt_fa,
        fmt_fl,
        cur_ev_avg,
        cur_ev_last,
        if final_nc_avg.is_finite() { format!("{:.15e}", final_nc_avg) } else { "null".to_string() },
        if final_nc_last.is_finite() { format!("{:.15e}", final_nc_last) } else { "null".to_string() },
        max_burst_last,
        max_burst_step,
        fmt_sums,
        fmt_sums1e4,
        elapsed_ms
    );
}
