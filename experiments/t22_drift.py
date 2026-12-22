"""Topic 22, P4 and P4a: a cheap step in the iterates of plain pdcfr+ in place of a solve

    python experiments/t22_drift.py tune [JOBS]     constants of the ray and centre steps, on eight games outside the test sets
    python experiments/t22_drift.py duels [JOBS]    the chosen steps on topic 03's seven slow duels (P4, P4a)
    python experiments/t22_drift.py cycles [JOBS]   the same on the four cycle games
    python experiments/t22_drift.py where [JOBS]    on all 58 games: is there a ray while the support is unsettled?
    python experiments/t22_drift.py collect

Definitions ("Details fixed before the runs" in the topic file). Points: midpoints of two consecutive iterates, as the plans
of both players side by side. A jump is tried when the passes since the last accepted jump reach 200, 250, 313, ...; the window
is the last fraction f of those passes, seen through K + 1 evenly spaced midpoints (the ray always uses K = 20).

    bound    the least squares slope over the window, followed from the last midpoint until a sequence reaches 0
    search   the best of 10 lengths along it: the bound times 1, 1/2, ..., 1/512
    centre   reduced rank extrapolation of the midpoints: the affine combination whose combined step is smallest
    map      t22_solve.nearest on the last iterate's support (a linear solve, for reference)

The point is taken if its NashConv is under `factor` times the current iterate's. A jump sets every infoset's strategy where the point
has weight, keeps the infoset's regret sum and zeroes the last regrets. Cost = passes + NashConv evaluations for jumps.
Arrival: the first reading (every 100 passes, or at a jump) with NashConv at or below 1e-13 of the range.
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t22_runs as R  # noqa: E402
import t22_solve as T  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = T.RESULTS
SEVEN = ["duel:seed=9", "duel:seed=68", "duel:seed=10", "duel:seed=64", "duel:seed=932+reveal:0.7", "duel:seed=55", "duel:seed=56"]
CYCLES = ["leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=34", "signal:seed=5"]
TUNE = ["duel:seed=11", "duel:seed=38", "duel:seed=65", "leduc", "leduc:ranks=5", "signal:seed=1", "signal:seed=37", "signal:seed=48"]
TUNE_CAP = {"duel:seed=11": 140_000, "duel:seed=65": 280_000}      # just past topic 03's arrival
FLOOR = 1e-13
FIRST, GROWTH = 200, 1.25
CHOSEN = T.SCRATCH / "chosen-drift.txt"


def scaled(G, k):
    if float(k) != 1.0:
        G.A = G.A * float(k)
        G.AT = G.A.T.tocsr()
        G.range *= float(k)
    return G


def check_points():
    n, x = [], float(FIRST)
    while x < 4e6:
        n.append(int(round(x)))
        x *= GROWTH
    return n


def positions(n, f, K):
    """The K + 1 counts (passes since the last jump) whose midpoints the check at count n looks at"""
    return np.unique(np.round(np.linspace(n * (1 - f), n, K + 1)).astype(int).clip(1))


class Jumping:
    def __init__(self, G, arm, f=0.5, factor=0.5, K=20):
        self.G, self.arm, self.f, self.factor, self.K = G, arm, f, factor, K if arm == "centre" else 20
        self.r = T.CFR(G, "pdcfr+")
        self.evals, self.count, self.jumps = 0, 0, []
        self.n0 = G.side[0].n
        self.checks = check_points()
        self.need = {}                                       # count -> which checks need the midpoint there
        if arm in ("bound", "search", "centre"):
            for n in self.checks:
                for c in positions(n, f, self.K):
                    self.need.setdefault(int(c), []).append(n)
        self.need_before = {c - 1 for c in self.need}
        self.store, self.prev = {}, None
        self.checkset = set(self.checks) if arm != "none" else set()

    def plans(self):
        return [self.G.side[p].plan(s) for p, s in enumerate(self.r.last())]

    def step(self):
        self.r.step()
        self.count += 1
        c = self.count
        if c in self.need or c in self.need_before:
            x = np.concatenate(self.plans())
            if c in self.need and self.prev is not None and self.prev[0] == c - 1:
                self.store[c] = (0.5 * (x + self.prev[1]))
                if len(self.store) > 4 * self.K + 200:
                    lo = (1 - self.f) * c - 2
                    self.store = {k: v for k, v in self.store.items() if k >= lo}
            self.prev = (c, x)
        if c in self.checkset:
            return self.try_jump()
        return None

    def behaviours(self, z):
        """The behaviours of a point (both plans side by side), and where it has weight"""
        out = []
        for p, v in enumerate((z[:self.n0], z[self.n0:])):
            sd = self.G.side[p]
            v = np.maximum(v, 0.0)
            tot = np.add.reduceat(v[1:], sd.start - 1)
            out.append((sd.behaviour(v, self.r.last()[p]), tot > 0))
        return out

    def score(self, z):
        self.evals += 1
        b = self.behaviours(z)
        return self.G.nash_conv([self.G.side[p].plan(b[p][0]) for p in (0, 1)]), b

    def window(self, n):
        c = [k for k in positions(n, self.f, self.K) if k in self.store]
        return np.array(c, float), np.array([self.store[k] for k in c])

    def ray(self, n):
        c, Z = self.window(n)
        if len(c) < 3:
            return None
        t = c - c.mean()
        b = (t @ (Z - Z.mean(axis=0))) / (t @ t)
        z = Z[-1]
        down = (z > 1e-9) & (b < 0)
        if not down.any():
            return None
        lam = float((z[down] / -b[down]).min())
        steps = [lam] if self.arm == "bound" else [lam * 0.5 ** i for i in range(10)]
        return z, b, steps

    def centre(self, n):
        c, Z = self.window(n)
        if len(c) < 4:
            return None
        return extrapolate(Z)

    def try_jump(self):
        G = self.G
        x = self.plans()
        now = G.nash_conv(x)
        self.evals += 1
        cands = []
        if self.arm in ("bound", "search"):
            q = self.ray(self.count)
            if q is not None:
                cands = [(q[0] + s * q[1], s) for s in q[2]]
        elif self.arm == "centre":
            z = self.centre(self.count)
            if z is not None:
                cands = [(z, 0.0)]
        elif self.arm == "map":
            on = T.close(G, [v > 1e-9 for v in x], prefer=self.r.last())
            y, _, _ = T.nearest(G, on, x)
            cands = [(np.concatenate(y), 0.0)]
        best = None
        for z, s in cands:
            nc, b = self.score(z)
            if best is None or nc < best[0]:
                best = (nc, b, s)
        if best is None or not best[0] < self.factor * now:
            return None
        before = self.sums()
        for p in (0, 1):
            sd = G.side[p]
            b, w = best[1][p]
            S = np.add.reduceat(self.r.R[p][1:], sd.start - 1)
            use = (w & (S > 0))[sd.seq_inf[1:]]
            self.r.R[p][1:] = np.where(use, b[1:] * S[sd.seq_inf[1:]], self.r.R[p][1:])
            self.r.m[p][1:] = np.where(use, 0.0, self.r.m[p][1:])
        real = G.nash_conv(self.plans())
        self.jumps.append({"pass": self.r.t, "window": int(round(self.f * self.count)), "step": best[2], "nc_before": now, "nc_point": best[0], "nc_after": real,
                           "S_before": before, "S_after": self.sums()})
        self.count, self.store, self.prev = 0, {}, None
        return real

    def sums(self):
        """Geometric mean of the regret sums of the infosets the last iterate reaches, over the range"""
        x = self.plans()
        out = []
        for p in (0, 1):
            sd = self.G.side[p]
            S = np.add.reduceat(self.r.R[p][1:], sd.start - 1)
            ok = (x[p][sd.parent] > 1e-9) & (S > 0)
            out.append(np.log(S[ok] / self.G.range))
        return float(np.exp(np.concatenate(out).mean()))


def extrapolate(Z):
    """Reduced rank extrapolation: the affine combination of Z[1:] whose combined step is smallest (least squares, singular
    values under 1e-12 of the largest dropped)"""
    D = np.diff(Z, axis=0)
    size = np.linalg.norm(D, axis=1).max()
    if not size > 0:
        return None
    # minimise |c D| with sum c = 1: c = first difference parametrisation, c = e_last + N g
    k = len(D)
    N = np.vstack([np.eye(k - 1), -np.ones(k - 1)])
    M, rhs = (N.T @ D).T / size, -D[-1] / size
    g = np.linalg.lstsq(M, rhs, rcond=1e-12)[0]
    c = N @ g
    c[-1] += 1.0
    return c @ Z[1:]


def run_one(job):
    kind, game, k, arm, f, factor, K, cap = job
    out = R.part("drift-" + kind, game, k, arm, f, factor, K)
    if out.exists():
        return
    t0 = time.process_time()
    G = scaled(T.Game(game), k)
    J = Jumping(G, arm, f, factor, K)
    trace, cost, passes = [], np.nan, np.nan
    s_later = []
    while J.r.t < cap:
        got = J.step()
        t = J.r.t
        nc = got
        if t % 100 == 0 and got is None:
            nc = G.nash_conv(J.plans())
        if nc is not None and (t % 1000 == 0 or got is not None):
            trace.append((t, t + J.evals, nc))
        for j in J.jumps[-1:]:
            if t == j["pass"] + 1000:
                j["S_1000"] = J.sums()
        if nc is not None and nc <= FLOOR:
            cost, passes = t + J.evals, t
            break
    x = {"kind": kind, "game": game, "copy": k, "arm": arm, "f": f, "factor": factor, "K": K, "cap": cap, "cost": cost, "passes": passes, "evals": J.evals,
         "jumps": len(J.jumps), "nc_end": float(nc if nc is not None else G.nash_conv(J.plans())), "end": J.r.t, "S_end": J.sums(), "seconds": time.process_time() - t0}
    R.save(out, {"row": x, "trace": trace, "jumps": J.jumps})
    print(f"  {kind} {game} x{k} {arm} f={f} factor={factor} K={K}: cost {cost} after {J.r.t} passes, {len(J.jumps)} jumps, nc {x['nc_end']:.1e} [{x['seconds']:.0f} s]", flush=True)


def tune(jobs):
    todo = []
    for g in TUNE:
        cap = TUNE_CAP.get(g, 60_000 if g != "leduc" else 90_000)
        todo.append(("tune", g, "1", "none", 0, 0, 0, cap))
        for f in (0.5, 0.1):
            for factor in (0.5, 1.0):
                for arm in ("bound", "search"):
                    todo.append(("tune", g, "1", arm, f, factor, 20, cap))
                for K in (10, 20):
                    todo.append(("tune", g, "1", "centre", f, factor, K, cap))
    todo.sort(key=lambda j: -j[-1])
    R.pool_run(run_one, todo, jobs)


def tuned():
    """arm -> (f, factor, K)"""
    out = {}
    for line in CHOSEN.read_text().splitlines():
        a, f, factor, K = line.split()[:4]
        out[a] = (float(f), float(factor), int(K))
    return out


# Where "under 2x" is decided: half of the plain run's arrival where it is measured (1,069,000, 1,730,000 and 2,206,000 passes in topic
# 18's readings), else 500,000 passes, compared pass by pass. On 68 and 10 the caps are a little short of the half, but no jump was
# taken there and the next check comes after it, so those runs are the plain run up to that point.
RAY_CAP = {"duel:seed=9": 535_000, "duel:seed=68": 820_000, "duel:seed=10": 1_060_000}


def duels(jobs):
    c = tuned()
    todo = []
    for g in SEVEN:
        for k in ("1", "1.0000000001"):
            todo.append(("duels", g, k, "centre", *c["centre"], 1_060_000))
        todo.append(("duels", g, "1", "map", 0, 0.5, 0, 1_060_000))
        for arm in ("bound", "search"):
            todo.append(("duels", g, "1", arm, *c[arm], RAY_CAP.get(g, 500_000)))
    todo.sort(key=lambda j: j[3] in ("centre", "map"))
    R.pool_run(run_one, todo, jobs)


CYCLE_CAP = {"leduc:cap=1": 800_000, "leduc+skew:2:883+drop:0.25:838": 100_000, "signal:seed=34": 300_000, "signal:seed=5": 130_000}


def cycles(jobs):
    c = tuned()
    todo = []
    for g in CYCLES:
        for k in ("1", "1.0000000001"):
            todo.append(("cycles", g, k, "none", 0, 0, 0, CYCLE_CAP[g]))
            for arm in ("bound", "search", "centre"):
                todo.append(("cycles", g, k, arm, *c[arm], CYCLE_CAP[g]))
    todo.sort(key=lambda j: -j[-1])
    R.pool_run(run_one, todo, jobs)


def where_one(game):
    """Plain pdcfr+ at 2,000, 5,000 and 20,000: is the drift of the midpoints straight, and what does a step along it give?"""
    out = R.part("drift-where", game)
    if out.exists():
        return
    G = T.Game(game)
    r = T.CFR(G, "pdcfr+")
    value = T.loop(G, T.full_set(G), max_rounds=0)[2][0]["value"]
    settle = pd.read_csv(RESULTS / "t03-runs.csv.gz")
    settle = settle[(settle.rule == "pdcfr+") & (settle.game == game)].iloc[0]
    rows = []
    want = {}
    for t in (2000, 5000, 20000):
        for c in np.unique(np.round(np.linspace(t - 2 * (t // 10), t, 41)).astype(int)):
            want.setdefault(int(c), set()).add((t, "short"))
        for c in np.unique(np.round(np.linspace(t // 2, t, 21)).astype(int)):
            want.setdefault(int(c), set()).add((t, "long"))
    keep, prev = {}, None
    while r.t < 20000:
        r.step()
        t = r.t
        if t in want or t + 1 in want:
            x = np.concatenate([G.side[p].plan(s) for p, s in enumerate(r.last())])
            if t in want:
                for w in want[t]:
                    keep.setdefault(w, []).append((t, 0.5 * (x + prev)))
            prev = x
        if t in (2000, 5000, 20000):
            n0 = G.side[0].n
            plans = [x[:n0], x[n0:]]
            now = G.nash_conv(plans)
            c = np.array([a for a, _ in keep[(t, "short")]], float)
            Z = np.array([b for _, b in keep[(t, "short")]])
            mid = t - t // 10
            i1, i2 = c <= mid, c >= mid
            slope = lambda a, B: ((a - a.mean()) @ (B - B.mean(axis=0))) / ((a - a.mean()) @ (a - a.mean()))
            b1, b2 = slope(c[i1], Z[i1]), slope(c[i2], Z[i2])
            fit = Z[i2].mean(axis=0) + np.outer(c[i2] - c[i2].mean(), b2)
            tot = ((Z[i2] - Z[i2].mean(axis=0)) ** 2).sum()
            straight = 1 - ((Z[i2] - fit) ** 2).sum() / tot if tot > 0 else np.nan
            cos = b1 @ b2 / max(np.linalg.norm(b1) * np.linalg.norm(b2), 1e-300)
            z = Z[-1]
            res = {}

            def score(v):
                pl = []
                for p, a in enumerate((v[:n0], v[n0:])):
                    sd = G.side[p]
                    pl.append(sd.plan(sd.behaviour(np.maximum(a, 0.0), sd.behaviour(plans[p], sd.uniform()))))
                return G.nash_conv(pl)
            down = (z > 1e-9) & (b2 < 0)
            if down.any():
                lam = float((z[down] / -b2[down]).min())
                s = [score(z + lam * 0.5 ** i * b2) for i in range(10)]
                res = {"nc_bound": s[0], "nc_search": min(s), "bound_passes": lam}
            e = extrapolate(np.array([b for _, b in keep[(t, "long")]]))
            on = T.close(G, [v > 1e-9 for v in plans], prefer=r.last())
            gaps, _, _ = T.holds(G, on, value)
            rows.append({"game": game, "t": t, "nc": now, "nc_mid": score(z), "cosine": cos, "straight": straight, **res, "nc_centre": score(e) if e is not None else np.nan,
                         "t_settle": settle.t_settle, "settled": bool(t >= settle.t_settle), "gap_p1": gaps[0], "gap_p2": gaps[1]})
    R.save(out, rows)


def where(jobs):
    med, _ = R.the58()
    size = pd.read_csv(RESULTS / "t03-runs.csv.gz").groupby("game").sequences.max()
    R.pool_run(where_one, sorted(med.index, key=lambda g: -size[g]), jobs)


def collect():
    rows, trace, jumps = [], [], []
    for kind in ("tune", "duels", "cycles"):
        for f in sorted((R.PARTS / ("drift-" + kind)).glob("*.pkl")) if (R.PARTS / ("drift-" + kind)).exists() else []:
            x = R.load(f)
            r = x["row"]
            rows.append(r)
            key = {c: r[c] for c in ("kind", "game", "copy", "arm", "f", "factor", "K")}
            if kind != "tune":
                tr = x["trace"]
                keep = [y for i, y in enumerate(tr) if y[0] % 10_000 == 0 or i == len(tr) - 1 or y[0] < 20_000]
                trace += [{**key, "t": a, "cost": b, "nc": c} for a, b, c in keep]
            jumps += [{**key, **j} for j in x["jumps"]]
    if rows:
        R.write("drift", rows)
        R.write("drift-trace", trace, 5)
        R.write("drift-jumps", jumps, 6)
    d = R.PARTS / "drift-where"
    if d.exists():
        R.write("drift-where", [r for f in sorted(d.glob("*.pkl")) for r in R.load(f)], 8)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    T.lower_priority()
    if what in ("tune", "duels", "cycles", "where"):
        globals()[what](jobs)
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
