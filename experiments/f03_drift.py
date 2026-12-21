"""Topic 03 follow-up 1: real drift or rounding on the duels that settle but never converge

    python experiments/f03_drift.py check            the double-double engine against float64 and decimal
    python experiments/f03_drift.py lp               restricted LPs on the settled supports
    python experiments/f03_drift.py rerun [JOBS]     float64 and double-double continuations, full dd runs
    python experiments/f03_drift.py copies [JOBS]    float64 rounding copies (payoffs x K) of the seven duels
    python experiments/f03_drift.py collect          merge the rerun parts into results/f03-drift-rerun.csv
    python experiments/f03_drift.py extend [JOBS]    float64 on from 900,000 until NashConv reaches 1e-13 (duel:9, duel:68)

The float64 engine is topic 03's (experiments/t03_neartie.py `Run`, `pdcfr+` as `lab run`
runs it). `np.longdouble` is float64 on this machine's numpy (Windows), so extended precision
here is double-double: every number a pair (hi, lo) with |lo| <= ulp(hi) / 2, about 106 bits,
with error-free transformations (two_sum, Dekker's two_prod) vectorised in numpy. The
double-double engine runs the same iteration with every array in double-double: regret sums,
predictions, behaviour, plans, gradients (the payoff matrix's float64 entries are the game),
counterfactual values, regrets and the discount d(t) = 1 - 1 / (t^2.3 + 1) (t^2.3 in float64,
which puts an error of about 1e-16 / t^2.3 into d). NashConv of a double-double profile is
evaluated in double-double.

Writes results/f03-drift-*.csv; state files go to F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/drift/.
"""

import decimal
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import t03_neartie as t03  # noqa: E402

RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/drift")
ALPHA = t03.ALPHA
START = 900_000
BUDGET = 1_000_000

# ---------------------------------------------------------------- double-double primitives

SPLIT = 134217729.0  # 2^27 + 1


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def split(a):
    t = SPLIT * a
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(a, b):
    s, e = two_sum(a[0], b[0])
    t, f = two_sum(a[1], b[1])
    e = e + t
    s, e = quick_two_sum(s, e)
    e = e + f
    return quick_two_sum(s, e)


def dd_neg(a):
    return -a[0], -a[1]


def dd_sub(a, b):
    return dd_add(a, dd_neg(b))


def dd_mul(a, b):
    p, e = two_prod(a[0], b[0])
    e = e + (a[0] * b[1] + a[1] * b[0])
    return quick_two_sum(p, e)


def dd_mul_d(a, b):
    p, e = two_prod(a[0], b)
    e = e + a[1] * b
    return quick_two_sum(p, e)


def dd_div(a, b):
    q1 = a[0] / b[0]
    r = dd_sub(a, dd_mul_d(b, q1))
    q2 = r[0] / b[0]
    r = dd_sub(r, dd_mul_d(b, q2))
    q3 = r[0] / b[0]
    q = quick_two_sum(q1, q2)
    return dd_add(q, (q3, np.zeros_like(q3)))


def dd(x):
    x = np.asarray(x, float)
    return x.copy(), np.zeros_like(x)


def dd_take(a, idx):
    return a[0][idx], a[1][idx]


def dd_where(mask, a, b):
    return np.where(mask, a[0], b[0]), np.where(mask, a[1], b[1])


def dd_gt(a, b):
    return (a[0] > b[0]) | ((a[0] == b[0]) & (a[1] > b[1]))


def dd_float(a):
    return a[0] + a[1]


# ---------------------------------------------------------------- double-double engine


def padded(groups, n_dummy):
    """A matrix of indices, one row per group, padded with n_dummy (an index of zero)"""
    m = max((len(g) for g in groups), default=0)
    out = np.full((len(groups), max(m, 1)), n_dummy, dtype=np.int64)
    for i, g in enumerate(groups):
        out[i, :len(g)] = g
    return out


class DDPlex:
    """t03's Plex with the per-level reductions as padded index matrices; arrays carry one
    extra zero entry at the end (index n) for the padding"""

    def __init__(self, px):
        self.px = px
        self.n = px.n
        self.levels = []
        for k0, k1, s0, s1, off, par in px.levels:
            seg = [list(range(px.starts[k], px.starts[k] + px.lens[k])) for k in range(k0, k1)]
            # infosets of this level grouped by their parent sequence
            parents = {}
            for k in range(k0, k1):
                parents.setdefault(int(px.parent[k]), []).append(k - k0)
            pseq = np.array(sorted(parents), dtype=np.int64)
            kids = padded([parents[q] for q in sorted(parents)], k1 - k0)
            seq_rows = np.repeat(np.arange(k1 - k0), px.lens[k0:k1])
            self.levels.append((k0, k1, s0, s1, padded(seg, self.n), pseq, kids, seq_rows))
        self.seq_inf = px.seq_inf
        self.seq_parent = px.seq_parent
        groups = [list(range(px.starts[k], px.starts[k] + px.lens[k])) for k in range(len(px.lens))]
        self.all_seg = padded(groups, self.n)
        self.inv_len = dd_div(dd(np.ones(len(px.lens))), dd(px.lens.astype(float)))

    def ext(self, a):
        return np.append(a[0], 0.0), np.append(a[1], 0.0)

    def seg_sum(self, a, seg):
        """sums of a over each row of seg (a extended with a trailing zero)"""
        s = dd_take(a, seg[:, 0])
        for i in range(1, seg.shape[1]):
            s = dd_add(s, dd_take(a, seg[:, i]))
        return s

    def seg_max(self, a, seg, valid):
        s = dd_take(a, seg[:, 0])
        for i in range(1, seg.shape[1]):
            b = dd_take(a, seg[:, i])
            use = valid[:, i] & dd_gt(b, s)
            s = dd_where(use, b, s)
        return s

    def match(self, v):
        pos = dd_where(v[0] > 0, v, dd(np.zeros(self.n)))
        pos = (np.where(np.arange(self.n) == 0, 0.0, pos[0]), np.where(np.arange(self.n) == 0, 0.0, pos[1]))
        tot = self.seg_sum(self.ext(pos), self.all_seg)
        t = dd_take(tot, self.seq_inf[1:])
        ok = t[0] > 0
        safe_t = dd_where(ok, t, dd(np.ones(len(ok))))
        q = dd_div((pos[0][1:], pos[1][1:]), safe_t)
        u = dd_take(self.inv_len, self.seq_inf[1:])
        q = dd_where(ok, q, u)
        return np.concatenate([[0.0], q[0]]), np.concatenate([[0.0], q[1]])

    def plan(self, sigma):
        x = (np.zeros(self.n), np.zeros(self.n))
        x[0][0] = 1.0
        for k0, k1, s0, s1, seg, pseq, kids, rows in self.levels:
            par = dd_take(x, self.seq_parent[s0:s1])
            v = dd_mul(par, (sigma[0][s0:s1], sigma[1][s0:s1]))
            x[0][s0:s1], x[1][s0:s1] = v
        return x

    def regrets(self, sigma, g):
        u = (g[0].copy(), g[1].copy())
        r = (np.zeros(self.n), np.zeros(self.n))
        for k0, k1, s0, s1, seg, pseq, kids, rows in reversed(self.levels):
            prod = dd_mul(self.ext(sigma), self.ext(u))
            v = self.seg_sum(prod, seg)                      # per infoset of the level
            rr = dd_sub((u[0][s0:s1], u[1][s0:s1]), dd_take(v, rows))
            r[0][s0:s1], r[1][s0:s1] = rr
            vext = (np.append(v[0], 0.0), np.append(v[1], 0.0))
            add = self.seg_sum(vext, kids)                   # per parent sequence
            new = dd_add(dd_take(u, pseq), add)
            u[0][pseq], u[1][pseq] = new
        return r

    def best(self, g):
        u = (g[0].copy(), g[1].copy())
        for k0, k1, s0, s1, seg, pseq, kids, rows in reversed(self.levels):
            valid = seg < self.n
            v = self.seg_max(self.ext(u), seg, valid)
            vext = (np.append(v[0], 0.0), np.append(v[1], 0.0))
            add = self.seg_sum(vext, kids)
            new = dd_add(dd_take(u, pseq), add)
            u[0][pseq], u[1][pseq] = new
        return u[0][0], u[1][0]


class DDMatrix:
    """A CSR matrix as padded rows, for double-double products with a float64 matrix"""

    def __init__(self, M):
        M = M.tocsr()
        n = M.shape[0]
        lens = np.diff(M.indptr)
        m = max(int(lens.max()) if n else 1, 1)
        self.cols = np.full((n, m), M.shape[1], dtype=np.int64)
        self.vals = np.zeros((n, m))
        for i in range(n):
            a, b = M.indptr[i], M.indptr[i + 1]
            self.cols[i, :b - a] = M.indices[a:b]
            self.vals[i, :b - a] = M.data[a:b]

    def dot(self, y, sign=1.0):
        ye = (np.append(y[0], 0.0), np.append(y[1], 0.0))
        s = dd_mul_d(dd_take(ye, self.cols[:, 0]), sign * self.vals[:, 0])
        for i in range(1, self.cols.shape[1]):
            s = dd_add(s, dd_mul_d(dd_take(ye, self.cols[:, i]), sign * self.vals[:, i]))
        return s


def d_dd(t):
    """d(t) = t^a / (t^a + 1) = 1 - 1 / (t^a + 1) in double-double (t^a in float64)"""
    ta = float(t) ** ALPHA
    one = dd(np.array([1.0]))
    return dd_sub(one, dd_div(one, dd_add(dd(np.array([ta])), one)))


class DDRun:
    """t03's Run (pdcfr+ only) in double-double"""

    def __init__(self, eng):
        self.eng = eng
        self.px = [DDPlex(eng.px[0]), DDPlex(eng.px[1])]
        self.A = DDMatrix(eng.A)
        self.AT = DDMatrix(eng.AT)
        self.R = [dd(np.zeros(p.n)) for p in self.px]
        self.m = [dd(np.zeros(p.n)) for p in self.px]
        self.t = 0
        self.sigma = [p.match(dd(np.zeros(p.n))) for p in self.px]

    def from_float(self, run):
        """start from a float64 Run's state"""
        self.R = [dd(r) for r in run.R]
        self.m = [dd(m) for m in run.m]
        self.t = run.t
        self.sigma = [dd(s) for s in run.sigma]

    def gradient(self, p, other):
        return self.A.dot(other) if p == 0 else self.AT.dot(other, -1.0)

    def step(self):
        px = self.px
        self.t += 1
        t = self.t
        if t > 1:
            f = d_dd(t - 1)
            self.R = [dd_mul(r, (np.full_like(r[0], f[0][0]), np.full_like(r[0], f[1][0]))) for r in self.R]
        sig = [px[p].match(dd_add(self.R[p], self.m[p])) for p in (0, 1)]
        plans = [px[p].plan(sig[p]) for p in (0, 1)]
        for p in (0, 1):
            r = px[p].regrets(sig[p], self.gradient(p, plans[1 - p]))
            s = dd_add(self.R[p], r)
            self.R[p] = dd_where(s[0] > 0, s, dd(np.zeros(px[p].n)))
            self.m[p] = r
            sig[p] = px[p].match(dd_add(self.R[p], self.m[p]))
            plans[p] = px[p].plan(sig[p])
        f = d_dd(t)
        self.sigma = [px[p].match(dd_add(dd_mul(self.R[p], (np.full_like(self.R[p][0], f[0][0]), np.full_like(self.R[p][0], f[1][0]))),
                                         self.m[p])) for p in (0, 1)]

    def plans(self):
        return [self.px[p].plan(self.sigma[p]) for p in (0, 1)]

    def nash_conv(self, plans=None):
        plans = plans or self.plans()
        b0 = self.px[0].best(self.gradient(0, plans[1]))
        b1 = self.px[1].best(self.gradient(1, plans[0]))
        s = dd_add((np.array([b0[0]]), np.array([b0[1]])), (np.array([b1[0]]), np.array([b1[1]])))
        return float(s[0][0] + s[1][0]) / self.eng.range


# ---------------------------------------------------------------- checks


def decimal_matrix_run(A, lens, iters, prec=60):
    """pdcfr+ on a game whose infosets all hang from the empty sequence (one level: the
    plan is the behaviour), in decimal arithmetic, the discount as the double-double engine
    computes it. A is the payoff matrix without the empty sequences; lens[p] the infosets'
    sizes in internal order. Returns both players' behaviour."""
    D = decimal.Decimal
    ctx = decimal.getcontext()
    ctx.prec = prec
    n0, n1 = A.shape
    Ad = [[D(float(A[i, j])) for j in range(n1)] for i in range(n0)]
    segs = []
    for p in (0, 1):
        out, k = [], 0
        for L in lens[p]:
            out.append(list(range(k, k + int(L))))
            k += int(L)
        segs.append(out)

    def match(v, p):
        res = [D(0)] * len(v)
        for seg in segs[p]:
            pos = [v[i] if v[i] > 0 else D(0) for i in seg]
            tot = sum(pos, D(0))
            for i, x in zip(seg, pos):
                res[i] = x / tot if tot > 0 else D(1) / D(len(seg))
        return res

    def dval(t):
        ta = D(float(t) ** ALPHA)
        return D(1) - D(1) / (ta + D(1))

    R = [[D(0)] * n0, [D(0)] * n1]
    m = [[D(0)] * n0, [D(0)] * n1]
    sigma = None
    for t in range(1, iters + 1):
        if t > 1:
            f = dval(t - 1)
            R = [[x * f for x in r] for r in R]
        sig = [match([a + b for a, b in zip(R[p], m[p])], p) for p in (0, 1)]
        for p in (0, 1):
            if p == 0:
                g = [sum((Ad[i][j] * sig[1][j] for j in range(n1)), D(0)) for i in range(n0)]
            else:
                g = [-sum((Ad[i][j] * sig[0][i] for i in range(n0)), D(0)) for j in range(n1)]
            r = [D(0)] * len(g)
            for seg in segs[p]:
                v = sum((sig[p][i] * g[i] for i in seg), D(0))
                for i in seg:
                    r[i] = g[i] - v
            R[p] = [max(a + b, D(0)) for a, b in zip(R[p], r)]
            m[p] = r
            sig[p] = match([a + b for a, b in zip(R[p], m[p])], p)
        f = dval(t)
        sigma = [match([a * f + b for a, b in zip(R[p], m[p])], p) for p in (0, 1)]
    return sigma


def check():
    out = []
    for name in ("duel:seed=9", "duel:seed=68", "kuhn", "leduc:cap=1"):
        eng = t03.Engine(t03.build(name, t03.export(name)))
        r64, rdd = t03.Run(eng, "pdcfr+"), DDRun(eng)
        t0 = time.time()
        diffs = {}
        for it in range(1, 301):
            r64.step()
            rdd.step()
            if it in (1, 10, 100, 300):
                diffs[it] = max(np.abs(r64.sigma[p] - dd_float(rdd.sigma[p])).max() for p in (0, 1))
        sec = (time.time() - t0) / 300
        line = f"{name}: max |sigma_f64 - sigma_dd| after 1/10/100/300 iterations " + " / ".join(f"{diffs[k]:.1e}" for k in sorted(diffs))
        line += f"; NashConv f64 {eng.nash_conv(r64.plans()) / eng.range:.3e}, dd {rdd.nash_conv():.3e}; ~{sec * 1e3:.2f} ms an iteration (f64+dd)"
        print(line, flush=True)
        out.append(line)
    # duel:seed=9's infosets all hang from the empty sequence: the double-double engine against decimal at 60 digits
    name = "duel:seed=9"
    eng = t03.Engine(t03.build(name, t03.export(name)))
    A = eng.A.toarray()[1:, 1:]  # row and column 0 are the empty sequences
    for iters in (20, 50, 100, 400):
        assert all(len(px.levels) == 1 for px in eng.px)
        ref = decimal_matrix_run(A, [eng.px[0].lens, eng.px[1].lens], iters)
        rdd = DDRun(eng)
        for _ in range(iters):
            rdd.step()
        err = 0.0
        for p in (0, 1):
            dsig = rdd.sigma[p]
            for j in range(1, eng.px[p].n):
                exact = ref[p][j - 1]
                got = decimal.Decimal(float(dsig[0][j])) + decimal.Decimal(float(dsig[1][j]))
                err = max(err, abs(float(got - exact)))
        r64 = t03.Run(eng, "pdcfr+")
        for _ in range(iters):
            r64.step()
        err64 = max(abs(float(r64.sigma[p][j]) - float(ref[p][j - 1])) for p in (0, 1) for j in range(1, eng.px[p].n))
        line = f"{name} after {iters}: max |dd - decimal(60 digits)| {err:.1e}; max |f64 - decimal| {err64:.1e}"
        print(line, flush=True)
        out.append(line)
    (RESULTS / "f03-drift-check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the seven duels


def drift_duels():
    """topic 03's duels whose support settled but which never converged"""
    r = pd.read_csv(RESULTS / "t03-runs.csv.gz")
    p = r[r.rule == "pdcfr+"]
    p = p[p.converged.isna() & (p.t_settle <= p.iterations * 2 / 3) & p.game.str.startswith("duel")]
    return list(p.sort_values("final_nc").game)


def restricted_lp(name):
    """The settled support (sequences with realisation probability above 1e-9 in the final
    iterate of topic 03's run); the game restricted to it, solved for both players; whether
    its solution is an equilibrium of the full game"""
    raw = t03.export(name)
    game = t03.build(name, raw)
    eng = t03.Engine(game)
    cps = pickle.load(open(t03.SCRATCH / f"{t03.safe(name)}__1000000__pdcfr+.pkl", "rb"))
    x = [eng.to_original(p, cps[-1]["x"][p]) for p in (0, 1)]
    supp = [xp > 1e-9 for xp in x]
    sf = game.sf
    sols, vals = [], []
    for p in (0, 1):
        A_ub, b_ub, A_eq, b_eq, bounds, nx, f = sf.lp(p)
        keep_rows = np.flatnonzero(supp[1 - p])          # the opponent's best-response rows for its supported sequences
        A_ub = csr_matrix(A_ub)[keep_rows]
        b_ub = b_ub[keep_rows]
        bounds = [(0, None) if supp[p][s] else (0, 0) for s in range(nx)] + bounds[nx:]
        c = np.concatenate([np.zeros(nx), -f])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=t03.HIGHS)
        assert res.status == 0, res.message
        vals.append(-res.fun)
        sols.append(np.maximum(res.x[:nx], 0.0))
    value = sf.solve(0)[0]
    nc_res = game.nash_conv(sols) / game.range
    final = cps[-1]
    row = {"game": name, "sequences": max(eng.px[0].n, eng.px[1].n), "support_p1": int(supp[0].sum()) - 1,
           "support_p2": int(supp[1].sum()) - 1, "value": value, "restricted_value_p1": vals[0], "restricted_value_p2": -vals[1],
           "value_gap": (vals[0] - value) / game.range, "value_gap_p2": (-vals[1] - value) / game.range,
           "restricted_nc_full": nc_res, "final_nc": final["nc"],
           "final_l1_to_restricted": float(sum(np.abs(a - b).sum() for a, b in zip(x, sols)))}
    return row


def lp():
    rows = [restricted_lp(g) for g in drift_duels()]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "f03-drift-lp.csv", index=False)
    print(df.to_string())


def marks_dense(lo, hi):
    """topic 03's checkpoint grid in (lo, hi] plus every 10,000"""
    m = {t for t in t03.marks(BUDGET) if lo < t <= hi}
    m |= set(range(lo + 10_000, hi + 1, 10_000))
    return m


def state_path(name):
    return SCRATCH / f"{t03.safe(name)}__state{START}.pkl"


def rerun_one(args):
    """float64 to START (state saved), then float64 and double-double on to BUDGET from the
    same state; NashConv at topic 03's checkpoints and every 10,000"""
    name, kind = args
    out = SCRATCH / f"{t03.safe(name)}__{kind.replace(':', '-')}.pkl"   # no ':' in Windows file names
    if out.exists():
        return name, kind
    t03.lower_priority()
    eng = t03.Engine(t03.build(name, t03.export(name)))
    rows = []
    t0 = time.time()
    if kind in ("f64", "dd"):
        sp = state_path(name)
        if sp.exists():
            run = pickle.load(open(sp, "rb"))
            run.eng = eng
        else:
            run = t03.Run(eng, "pdcfr+")
            mk = t03.marks(BUDGET)
            while run.t < START:
                run.step()
                if run.t in mk:
                    rows.append({"game": name, "kind": "f64-prefix", "t": run.t, "nc": eng.nash_conv(run.plans()) / eng.range})
            e, run.eng = run.eng, None
            SCRATCH.mkdir(parents=True, exist_ok=True)
            pickle.dump(run, open(sp, "wb"))
            run.eng = e
        mk = marks_dense(START, BUDGET)
        if kind == "f64":
            while run.t < BUDGET:
                run.step()
                if run.t in mk:
                    pl = run.plans()
                    rows.append({"game": name, "kind": kind, "t": run.t, "nc": eng.nash_conv(pl) / eng.range,
                                 "nc_dd_eval": DDRun(eng).nash_conv([dd(a) for a in pl])})
        else:
            r = DDRun(eng)
            r.from_float(run)
            while r.t < BUDGET:
                r.step()
                if r.t in mk:
                    pl = r.plans()
                    rows.append({"game": name, "kind": kind, "t": r.t, "nc": eng.nash_conv([dd_float(a) for a in pl]) / eng.range,
                                 "nc_dd_eval": r.nash_conv(pl)})
    else:  # a full double-double run from the start
        r = DDRun(eng)
        mk = t03.marks(BUDGET) | set(range(10_000, BUDGET + 1, 10_000))
        stop = int(kind.split(":")[1])
        while r.t < stop:
            r.step()
            if r.t in mk:
                pl = r.plans()
                rows.append({"game": name, "kind": kind, "t": r.t, "nc": eng.nash_conv([dd_float(a) for a in pl]) / eng.range,
                             "nc_dd_eval": r.nash_conv(pl)})
    for x in rows:
        x["seconds"] = time.time() - t0
    pickle.dump(rows, open(out, "wb"))
    print(f"{name} {kind}: {len(rows)} checkpoints, last nc {rows[-1]['nc']:.3e} (dd eval {rows[-1].get('nc_dd_eval', np.nan):.3e}) "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return name, kind


RERUN = ["duel:seed=9", "duel:seed=68"]


def rerun(jobs):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    # the float64 prefix (to START) first, once per game, then the two continuations
    with Pool(jobs, initializer=t03.lower_priority) as pool:
        list(pool.imap_unordered(rerun_one, [(g, "f64") for g in RERUN]))
        list(pool.imap_unordered(rerun_one, [("duel:seed=9", "full:1000000"), ("duel:seed=68", f"full:{FULL68}")] +
                                 [(g, "dd") for g in RERUN]))
    collect_rerun()


def collect_rerun():
    rows = []
    for f in sorted(SCRATCH.glob("*__*.pkl")):
        if "state" in f.name or "copy" in f.name:
            continue
        rows += pickle.load(open(f, "rb"))
    pd.DataFrame(rows).to_csv(RESULTS / "f03-drift-rerun.csv", index=False)


FULL68 = 1_000_000
COPY_K = ["1.0000000001", "0.9999999999"]


def copy_one(args):
    """topic 03's float64 run on a copy with every payoff times K (the same game in exact
    arithmetic: regret matching and the discount are scale-free)"""
    name, k = args
    out = SCRATCH / f"{t03.safe(name)}__copy{k}.pkl"
    if out.exists():
        return name, k
    t03.lower_priority()
    raw = t03.export(name)
    nodes, children, chance, player = raw
    nodes = [(kind, first, edges, inf, value * float(k) if kind == 0 else value) for kind, first, edges, inf, value in nodes]
    eng = t03.Engine(t03.build(name, (nodes, children, chance, player)))
    run = t03.Run(eng, "pdcfr+")
    mk = t03.marks(BUDGET)
    rows = []
    t0 = time.time()
    while run.t < BUDGET:
        run.step()
        if run.t in mk:
            rows.append({"game": name, "kind": f"copy{k}", "t": run.t, "nc": eng.nash_conv(run.plans()) / eng.range})
    pickle.dump(rows, open(out, "wb"))
    print(f"{name} copy {k}: last nc {rows[-1]['nc']:.3e} [{time.time() - t0:.0f}s]", flush=True)
    return name, k


EXTEND_CAP = 3_000_000


def extend_one(name):
    """float64 on from the saved state at START until last-iterate NashConv reaches topic 03's
    floor (1e-13 of the range) at a 10,000 checkpoint, then 100,000 more, at most EXTEND_CAP.
    Tests the linear-rate extrapolation in results/f03-tables.md (follow-up 1, fits)."""
    out = SCRATCH / f"{t03.safe(name)}__extend.pkl"
    if out.exists():
        return name
    t03.lower_priority()
    eng = t03.Engine(t03.build(name, t03.export(name)))
    run = pickle.load(open(state_path(name), "rb"))
    run.eng = eng
    rows, t0, hit = [], time.time(), None
    while run.t < EXTEND_CAP and (hit is None or run.t < hit + 100_000):
        run.step()
        if run.t % 10_000 == 0:
            nc = eng.nash_conv(run.plans()) / eng.range
            rows.append({"game": name, "kind": "extend", "t": run.t, "nc": nc})
            if hit is None and nc <= t03.FLOOR:
                hit = run.t
    for x in rows:
        x["seconds"] = time.time() - t0
        x["first_floor"] = hit
    pickle.dump(rows, open(out, "wb"))
    print(f"{name} extend: floor first at {hit}, last nc {rows[-1]['nc']:.3e} at {rows[-1]['t']:,} [{time.time() - t0:.0f}s]", flush=True)
    return name


def extend(jobs):
    with Pool(jobs, initializer=t03.lower_priority) as pool:
        list(pool.imap_unordered(extend_one, RERUN))
    rows = []
    for f in sorted(SCRATCH.glob("*__extend.pkl")):
        rows += pickle.load(open(f, "rb"))
    pd.DataFrame(rows).to_csv(RESULTS / "f03-drift-extend.csv", index=False)


def copies(jobs):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tasks = [(g, k) for g in drift_duels() for k in COPY_K]
    with Pool(jobs, initializer=t03.lower_priority) as pool:
        list(pool.imap_unordered(copy_one, tasks))
    rows = []
    for f in sorted(SCRATCH.glob("*__copy*.pkl")):
        rows += pickle.load(open(f, "rb"))
    pd.DataFrame(rows).to_csv(RESULTS / "f03-drift-copies.csv", index=False)


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "check":
        check()
    elif what == "lp":
        lp()
    elif what == "rerun":
        rerun(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif what == "collect":
        collect_rerun()
    elif what == "extend":
        extend(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif what == "copies":
        copies(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    else:
        raise SystemExit(__doc__)
