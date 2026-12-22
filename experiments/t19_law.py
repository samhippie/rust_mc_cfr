"""Topic 19, P4a, P4b and P4d: why a two-cycle can last for ever, and the 1/T law

    python experiments/t19_law.py family     the cycling action's least and greatest probability over all equilibria (6 games)
    python experiments/t19_law.py matrix     random 2 x 3 matrix games whose second player has a family of equilibria
    python experiments/t19_law.py swing      signal:seed=63 and 44: the quantities the regrets conserve, and the drift they force
      -> results/t19-family.csv, t19-matrix.csv, t19-matrix-counts.csv, t19-swing.csv, t19-conserved.csv (.csv.gz)

The argument (in the topic file, with its proof for 2 x n games). If x' and x'' are two equilibrium plans of one player and the
other player only uses sequences that are best replies to both, then (x' - x'') . r = 0 for the regrets r of every pass. So
(x' - x'') . R changes only by the discount and by clipping, while a two-cycle makes the sums S grow. In a matrix game the
strategy then moves, inside the equilibrium family, towards the point s0 of its affine hull nearest to the origin, by
ds = (s0 - s) dS/S. Where s0 is negative at an action, that action's share is driven to 0; the swing, which is as large as the
share, dies with it as 1/T, and S stops short of the edge.

matrix  Payoffs to P1 [(1 - y) d_j; -y d_j]: P2 is indifferent at P1's mix (y, 1 - y), and every x with d.x = 0 is an equilibrium
        strategy of P2. d_j standard normal (both signs present), y uniform on [0.1, 0.9]. pdcfr+, alternating, from zero
        regrets, all games at once (the pass is checked against topic 03's engine). A game "still cycles" at T if an action's
        support status changes at every one of the 8 passes after it and the strategies move by more than 1e-9.
        Predicted for the flickering action a, with H = 1.5 h_max (theta = 1), rho = d_a^2/|d|^2, c = 1 - d_a sum(d)/|d|^2:
          share x T -> -3 (rho - 1 + 1/H^2) (2 - rho - 2 (1 - rho) H^2) / (rho c)
swing   At the saved states of t19_long.py. e runs over a basis of P2's moves inside the equilibrium set on the support. The
        drift: unknowns d ln S_I (played infosets) and dx (the basis); equations: e.dR = 0, and |R_I|^2 grows by what the
        identity gives for the two passes of the cycle. Everything on the right comes from the cycle itself (first order).
"""

import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t19_long as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from scipy.sparse import csr_matrix, vstack  # noqa: E402

M, Q, t03 = L.M, L.Q, L.t03


# ---------------------------------------------------------------- the family


def probability_bounds(eng, p, sequences, slack=1e-11):
    """The least and greatest probability of each of player p's sequences (original numbering) over p's equilibrium plans"""
    sf = eng.game.sf
    value, _ = sf.solve(p)
    A_ub, b_ub, A_eq, b_eq, bd, nx, f = sf.lp(p)
    nq = A_ub.shape[1] - nx
    rows = vstack([A_ub, csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1))]).tocsr()
    b = np.concatenate([b_ub, [-(value - slack * eng.range)]])
    out = []
    for s in sequences:
        for sign in (1, -1):
            c = np.zeros(nx + nq)
            c[s] = sign
            r = linprog(c, A_ub=rows, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=bd, method="highs", options=t03.HIGHS)
            out.append(sign * r.fun if r.status == 0 else np.nan)
    return out


def family():
    rows = []
    for g in L.NEVER:
        eng = M.engine(g)
        ids = [Q.infoset_ids(eng, p) for p in (0, 1)]
        targets = {("recorded", *L.TARGET[g])}
        x = pickle.load(open(L.part("long", g, "1"), "rb"))
        for f in x["flick"]:                    # every action that still flickers at the run's last checkpoint
            if f["T"] == x["row"]["T_end"]:
                t = (f["player"] - 1, f["infoset"], f["action"])
                if t != L.TARGET[g]:
                    targets.add(("other", *t))
        last = {(f["player"] - 1, f["infoset"], f["action"]): f for f in x["flick"] if f["T"] == x["row"]["T_end"]}
        for kind, p, inf, a in sorted(targets, key=lambda t: (t[0] != "recorded", t[1:])):
            q, k, j = L.where(eng, ids, (p, inf, a))
            px = eng.px[p]
            lo, hi, own_lo, own_hi = probability_bounds(eng, p, [int(px.perm[j]), int(px.perm[px.seq_parent[j]])])
            wide = probability_bounds(eng, p, [int(px.perm[j])], 1e-10)          # an isolated value's bounds open ten times as far
            f = last.get((p, inf, a), {})
            rows.append({"game": g, "kind": kind, "action": f"P{p + 1}I{inf}a{a}", "least": lo, "greatest": hi, "least_10": wide[0], "greatest_10": wide[1], "family": bool(hi - lo > 0.5 * (wide[1] - wide[0])),
                         "infoset_least": own_lo, "infoset_greatest": own_hi,
                         "share_max_at_end": f.get("share_max", np.nan), "share_min_at_end": f.get("share_min", np.nan), "own_reach_at_end": f.get("own_reach", np.nan)})
            print(rows[-1], flush=True)
    Q.write("t19-family", rows, "%.9g")


# ---------------------------------------------------------------- 2 x 3 games


def match(v):
    p = np.maximum(v, 0.0)
    s = p.sum(-1, keepdims=True)
    return np.where(s > 0, p / np.where(s > 0, s, 1.0), 1.0 / v.shape[-1])


class Batch:
    """pdcfr+ on many matrix games at once (A: games x rows x columns, P1's payoffs)"""

    def __init__(self, A):
        B, m, n = A.shape
        self.A, self.t = A, 0
        self.R, self.m = [np.zeros((B, m)), np.zeros((B, n))], [np.zeros((B, m)), np.zeros((B, n))]

    def step(self):
        self.t += 1
        if self.t > 1:
            f = t03.d(self.t - 1)
            self.R = [r * f for r in self.R]
        s0, s1 = match(self.R[0] + self.m[0]), match(self.R[1] + self.m[1])
        v = np.einsum("bij,bj->bi", self.A, s1)
        r = v - (s0 * v).sum(1, keepdims=True)
        self.R[0], self.m[0] = np.maximum(self.R[0] + r, 0.0), r
        x = match(self.R[0] + r)
        v = -np.einsum("bij,bi->bj", self.A, x)
        r = v - (s1 * v).sum(1, keepdims=True)
        self.R[1], self.m[1] = np.maximum(self.R[1] + r, 0.0), r

    def sigma(self):
        f = t03.d(self.t)
        return [match(self.R[p] * f + self.m[p]) for p in (0, 1)]


def as_tree(A):
    """A matrix game as topic 03's raw tree: P1 moves, P2 moves without seeing it"""
    m, n = A.shape
    nodes, children = [(2, 0, m, 0, 0.0)], list(range(1, m + 1))
    for i in range(m):
        nodes.append((3, len(children), n, 1, 0.0))
        children += [m + 1 + i * n + j for j in range(n)]
    nodes += [(0, len(children), 0, 0, float(A[i, j])) for i in range(m) for j in range(n)]
    return nodes, children, [0.0] * len(children), [0, 1]


def matrix(games=2000, T=300_000):
    rng = np.random.default_rng(19)
    d = rng.standard_normal((4 * games, 3))
    d = d[(d.min(1) < 0) & (d.max(1) > 0)][:games]
    y = rng.uniform(0.1, 0.9, len(d))
    A = np.stack([(1 - y)[:, None] * d, -y[:, None] * d], axis=1)
    # the pass against topic 03's engine
    err = 0.0
    for i in range(3):
        eng = t03.Engine(t03.build(f"2x3 #{i}", as_tree(A[i])))
        r, b = M.Run(eng), Batch(A[i:i + 1])
        for _ in range(2000):
            r.step()
            b.step()
        err = max(err, *(np.abs(r.sigma()[p][1:] - b.sigma()[p][0]).max() for p in (0, 1)))
    print(f"the batch's pass against topic 03's engine, 3 games, 2,000 passes: {err:.1e}", flush=True)
    dd = (d ** 2).sum(1)
    s0 = 1 - (d.sum(1) / dd)[:, None] * d
    s0 /= s0.sum(1, keepdims=True)                      # the point of {d.x = 0, sum x = 1} nearest to the origin
    b, seen = Batch(A), {}
    marks = [1000, 3000, 10_000, 30_000, 100_000, 200_000, T]
    t0 = time.time()
    for mark in marks:
        while b.t < mark:
            b.step()
        S = [b.R[p].sum(1) for p in (0, 1)]
        R = [b.R[p].copy() for p in (0, 1)]
        look = Batch(A)
        look.t, look.R, look.m = b.t, [r.copy() for r in b.R], [r.copy() for r in b.m]
        s = [look.sigma()[1]]
        for _ in range(8):
            look.step()
            s.append(look.sigma()[1])
        s = np.stack(s)
        fl = ((s[1:] > 1e-9) != (s[:-1] > 1e-9)).sum(0)
        move = np.abs(np.diff(s, axis=0)).max((0, 2))
        seen[mark] = (S, s.max(0), fl, move)
        print(f"{mark:,}: {((fl == 8).any(1) & (move > 1e-9)).sum()} of {len(d)} games flicker, {(move > 1e-9).sum()} move [{time.time() - t0:.0f}s]", flush=True)
    rows, counts = [], []
    for mark in marks:
        S, top, fl, move = seen[mark]
        on = (fl == 8).any(1) & (move > 1e-9)
        h = np.sqrt((y ** 2 + (1 - y) ** 2) * ((d ** 2) * (top > 1e-9)).sum(1) / (S[0] * S[1]))       # on the actions played in the 8 passes
        counts.append({"above_edge": int((h > 2 / 3).sum()), "above_edge_flicker": int(((h > 2 / 3) & on).sum()), "h_max_rest": h[~on].max(), "T": mark, "games": len(d), "origin_point_outside": int((s0 < 0).any(1).sum()), "flicker": int(on.sum()), "move": int((move > 1e-9).sum()),
                       "flicker_origin_point_outside": int((on & (s0 < 0).any(1)).sum())})
    S, top, fl, move = seen[T]
    norm = y ** 2 + (1 - y) ** 2
    for i in np.flatnonzero((fl == 8).any(1) & (move > 1e-9)):
        a = int(np.argmax(fl[i]))
        h2 = norm[i] * dd[i] / (S[0][i] * S[1][i])
        rho, c, H2 = d[i, a] ** 2 / dd[i], 1 - d[i, a] * d[i].sum() / dd[i], 2.25 * h2
        rows.append({"game": int(i), "d1": d[i, 0], "d2": d[i, 1], "d3": d[i, 2], "y": y[i], "action": a, "origin_point_there": s0[i, a], "h_max": np.sqrt(h2),
                     "h_max_without": np.sqrt(h2 * (1 - rho)), **{f"shareT_{m}": seen[m][1][i, a] * m for m in marks if m >= 10_000},
                     "S2_100k": seen[100_000][0][1][i], "S2_end": S[1][i], "S1_100k": seen[100_000][0][0][i], "S1_end": S[0][i],
                     "shareT_predicted": -3 * (rho - 1 + 1 / H2) * (2 - rho - 2 * (1 - rho) * H2) / (rho * c)})
    Q.write("t19-matrix", rows, "%.9g")
    Q.write("t19-matrix-counts", counts)
    x = pd.DataFrame(rows)
    print(x.to_string())


# ---------------------------------------------------------------- signal:seed=63


def moves(eng, F, p):
    """An orthonormal basis (columns, over all of p's sequences) of p's plan changes on the support of the closed form F that keep
    every supported regret of the opponent where it is: the moves inside the equilibrium set"""
    q = 1 - p
    px, idx, cols = eng.px[p], F.idx[p], F.cols[p]
    A = eng.A[F.cols[0]][:, F.cols[1]].toarray()
    G = F.W[0] @ A if p == 1 else -(F.W[1] @ A.T)
    un, inv = np.unique(px.seq_inf[idx], return_inverse=True)
    E = np.zeros((len(un) + 1, len(cols)))
    E[0, 0] = 1.0
    col = np.full(px.n, -1)
    col[cols] = np.arange(len(cols))
    E[inv + 1, np.arange(1, len(cols))] = 1.0
    for i, k in enumerate(un):
        E[i + 1, col[px.parent[k]]] = -1.0
    B = np.vstack([G / np.abs(G).max(), E])
    U, s, Vt = np.linalg.svd(B, full_matrices=True)
    rank = int((s > 1e-10 * s[0]).sum())
    out = np.zeros((px.n, len(cols) - rank))
    out[cols] = Vt[rank:].T
    return out


def swing():
    rows, cons = [], []
    for g, k in [(g, k) for g in ("signal:seed=63", "signal:seed=44") for k in L.COPIES]:
        p, inf, act = L.TARGET[g]
        x = pickle.load(open(L.part("long", g, k), "rb"))
        eng = M.engine(g, k)
        ids = [Q.infoset_ids(eng, q) for q in (0, 1)]
        _, kk, j = L.where(eng, ids, L.TARGET[g])
        px = eng.px[p]
        T1 = x["row"]["T_end"]
        js = [L.where(eng, ids, (f["player"] - 1, f["infoset"], f["action"]))[2] for f in x["flick"] if f["T"] == T1]     # the actions that swing in and out
        assert j in js and all(f["player"] - 1 == p for f in x["flick"] if f["T"] == T1)
        F = L.local(eng, M.Run.at(eng, *x["states"][T1], T1))
        F.svd()
        E = moves(eng, F, p)
        base = None
        disc = {}
        acc = 1.0
        want = sorted(t for t in x["states"] if t >= 10_000)
        for t in range(1, T1 + 1):                    # product of the discounts applied after pass 1 .. t - 1
            if t in x["states"]:
                disc[t] = acc
            acc *= t03.d(t)
        for t in want:
            v = E.T @ (x["states"][t][0][p] / disc[t])
            size = np.linalg.norm(x["states"][t][0][p])
            if t >= 100_000:
                base = v if base is None else base
                cons.append({"game": g, "copy": k, "T": t, "moves": E.shape[1], "largest_change_since_100k": np.abs(v - base).max() / size, "largest_value": np.abs(v).max() / size,
                             "S_target": px.positive_sum(x["states"][t][0][p])[kk] / eng.range,
                             "regrets_change_since_100k": np.linalg.norm(x["states"][t][0][p] / disc[t] - x["states"][100_000][0][p] / disc[100_000]) / size})
        for t in want:
            if t < 100_000 and t not in (17783, 31623, 56234):
                continue
            r = M.Run.at(eng, *x["states"][t], t)
            if any((r.sigma()[p][i] > L.TAU) != (r.sigma()[p][j] > L.TAU) for i in js):
                continue                              # not all in the same phase: the two passes do not split into with and without
            if r.sigma()[p][j] > L.TAU:
                r.step()                              # start from the pass whose strategy leaves the action out
            sA = r.sigma()
            xA = [eng.px[q].plan(sA[q]) for q in (0, 1)]
            grow = np.zeros(len(px.lens))
            terms = np.zeros((4, len(px.lens)))
            zA = r.R[p] * t03.d(r.t) + r.m[p]
            at = r.t
            for i in range(2):
                f = t03.d(r.t)
                R, m = r.R[p] * f, r.m[p].copy()
                r.step()
                new, rr = r.R[p], r.m[p]
                z, u = R + m, R + rr
                parts = np.stack([rr * rr, -2 * m * rr, -2 * np.maximum(-z, 0) * rr, -np.maximum(-u, 0) ** 2])[:, 1:]
                terms += np.add.reduceat(parts, px.red, axis=1)
                if i == 0:
                    sB = r.sigma()
                    xB = [eng.px[q].plan(sB[q]) for q in (0, 1)]
            grow = terms.sum(axis=0)
            r2 = M.Run.at(eng, r.R, r.m, r.t)
            r2.step()
            mid = [(a + b) / 2 for a, b in zip(sA, sB)]
            nc_mid = eng.nash_conv([(a + b) / 2 for a, b in zip(xA, xB)]) / eng.range
            qshare = mid[p][j]
            # the drift from the conservation and the growth of each |R_I|^2
            Rm = r.R[p]
            S = px.positive_sum(Rm)
            plan = px.plan(np.where(F.on[p], mid[p], 0.0))
            played = np.unique(px.seq_inf[F.idx[p]])
            s = np.where(F.on[p], mid[p], 0.0)
            nI, nE = len(played), E.shape[1]
            own = plan[px.seq_parent]
            ds = np.where(F.on[p][:, None], (E - s[:, None] * E[px.seq_parent]) / np.where(own > 0, own, 1.0)[:, None], 0.0)   # per unit of each move
            ds[0] = 0.0
            Sq = S[px.seq_inf]
            dR_x = Sq[:, None] * ds
            for i in js:                              # how far below 0 the left-out action's played sum lies, per unit of its share
                dR_x[i] -= -zA[i] / mid[p][i] / 2 * ds[i]
            dR_S = np.zeros((px.n, nI))
            for c, I in enumerate(played):
                o = np.arange(px.starts[I], px.starts[I] + px.lens[I])
                dR_S[o, c] = S[I] * s[o]
            top = np.hstack([E.T @ dR_S, E.T @ dR_x])
            low = np.zeros((nI, nI + nE))
            rhs = np.concatenate([np.zeros(nE), grow[played]])
            for c, I in enumerate(played):
                o = np.arange(px.starts[I], px.starts[I] + px.lens[I])
                vec = S[I] * s[o]
                low[c] = 2 * np.concatenate([vec @ dR_S[o], vec @ dR_x[o]])
            sol = np.linalg.lstsq(np.vstack([top, low]), rhs, rcond=1e-13)[0]
            dq = ds[j] @ sol[nI:]
            real = (r2.sigma()[p][j] - sB[p][j]) / 2     # two passes on (the share is 0 on the passes between)
            I = int(np.flatnonzero(played == kk)[0])
            rows.append({"game": g, "copy": k, "T": at, "share_mid": qshare, "share_mid_x_T": qshare * at, "nc_x_T": eng.nash_conv(xA) / eng.range * at, "nc_next_x_T": eng.nash_conv(xB) / eng.range * at,
                         "nc_mid_x_T": nc_mid * at, "regret_sum_low_x_T": r.R[p][j] * at / eng.range, "drift_measured": real / qshare ** 2 / 2, "drift_predicted": dq / qshare ** 2 / 2,
                         "S_growth_predicted": sol[I] / qshare ** 2 / 2, "rr": terms[0][kk], "minus_2mr": terms[1][kk], "minus_2zr": terms[2][kk], "minus_uu": terms[3][kk],
                         "residual": np.linalg.norm(np.vstack([top, low]) @ sol - rhs) / np.linalg.norm(rhs)})
            print({a: (f"{b:.5g}" if isinstance(b, float) else b) for a, b in rows[-1].items()}, flush=True)
    Q.write("t19-swing", rows, "%.9g")
    Q.write("t19-conserved", cons, "%.9g")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("family", "matrix", "swing"):
        raise SystemExit(__doc__)
    {"family": family, "matrix": matrix, "swing": swing}[what]()
