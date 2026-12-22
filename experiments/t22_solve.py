"""Topic 22: a zero-sum game restricted to a support, solved exactly, and the loop that repairs the support

    python experiments/t22_solve.py check        tests on small games -> results/t22-check.txt

Semantics (these decide what a "violated action" is):

- A *restricted set* holds, for each player, a set of sequences closed upwards (a sequence's parent is in it)
  and complete downwards (every infoset whose parent sequence is in it has at least one allowed action).
  An infoset whose parent is not in the set has no allowed action: the player never gets there by its own play,
  in the restricted game or in a deviation of the OPPONENT, so it needs no strategy and gets none.
- The *restricted game* is the full game with both players held to their allowed sequences. One linear program
  gives both strategies: player 1's plan from the primal, player 2's from the duals.
- A *dead* infoset has its parent in the set, but no terminal below it (through allowed actions) can be reached
  by the opponent's allowed sequences. The restricted game says nothing about it, yet a deviation of the opponent
  can lead there. It is left out of the program and given a strategy by the `fill`: `run` plays the CFR run's own
  strategy there, cut to the allowed actions; `first` plays the first allowed action.
- The pair is scored in the FULL game: NashConv is the two best-response gains over all sequences.
- An action outside the set, at an infoset I whose parent is inside, is *violated* if playing it, with a best response
  over all actions everywhere else, gives the player more than its best allowed play gives, by over TOL (1e-13) of the
  payoff range. An action that beats the allowed ones at I alone does not count if getting to I costs more than it
  brings. So an action is violated if and only if a player can gain: no violated action means an equilibrium of the
  full game, and the other way round (up to TOL at each of the few levels of the tree).
- Repair rules: `path` adds one full best response per player (plain sequence-form double oracle); `best` adds at every
  such infoset its best action if that one is violated; `all` adds every violated action. Below an added
  action every newly opened infoset gets one action, the best response's.

Exactness: HiGHS runs at its tightest tolerances (1e-10) on payoffs scaled up to a largest entry of 100, and its
result is used only for its basis. The equations of that basis are solved again directly (sparse LU with two
refinement steps); negative entries are clipped and each infoset renormalised. The largest clipped entry and the
restricted game's own NashConv are recorded, and only the full game's NashConv of the final plans counts.
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.sparse as sp
from scipy.optimize._highspy import _core as hc
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t22")
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/bin/lab-33aca84+n10.exe"
BELOW_NORMAL = 0x00004000
TOL = 1e-13
SCALE = 100.0
NODE = np.dtype([("kind", "u1"), ("edges", "<u4"), ("infoset", "<u4"), ("value", "<f8")])


def lower_priority():
    if os.name == "nt":
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


# ---------------------------------------------------------------- the game in sequence form


class Side:
    """One player's sequences. 0 is the empty one; an infoset's sequences are contiguous, and infosets come in
    order of depth (then of the tree's own number). `ids`: the tree's infoset numbers"""

    def __init__(self, ids, lens, parent_inf, parent_act):
        # parent_inf: position in `ids` of the infoset the parent sequence belongs to (-1: the empty sequence)
        m = len(ids)
        depth = np.zeros(m, dtype=np.int64)
        while True:
            new = np.where(parent_inf < 0, 0, depth[parent_inf] + 1)
            if np.array_equal(new, depth):
                break
            depth = new
        order = np.lexsort((ids, depth))
        self.ids, self.lens, depth = ids[order], lens[order], depth[order]
        self.start = 1 + np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)
        self.n = int(1 + self.lens.sum())
        pos = np.empty(m, dtype=np.int64)
        pos[order] = np.arange(m)
        pi, pa = parent_inf[order], parent_act[order]
        self.parent = np.where(pi < 0, 0, self.start[pos[pi]] + pa)
        self.seq_inf = np.full(self.n, -1, dtype=np.int64)
        self.seq_inf[1:] = np.repeat(np.arange(m), self.lens)
        self.seq_parent = np.zeros(self.n, dtype=np.int64)
        self.seq_parent[1:] = self.parent[self.seq_inf[1:]]
        self.levels = []
        for d in range(int(depth.max()) + 1 if m else 0):
            k = np.flatnonzero(depth == d)
            k0, k1 = int(k[0]), int(k[-1]) + 1
            s0, s1 = int(self.start[k0]), int(self.start[k1 - 1] + self.lens[k1 - 1])
            self.levels.append((k0, k1, s0, s1, self.start[k0:k1] - s0, self.parent[k0:k1]))
        self.where = {int(i): k for k, i in enumerate(self.ids)}
        self.m = m

    def plan(self, sigma):
        """A behaviour strategy (per sequence) as a realisation plan"""
        x = np.empty(self.n)
        x[0] = 1.0
        for k0, k1, s0, s1, off, par in self.levels:
            x[s0:s1] = x[self.seq_parent[s0:s1]] * sigma[s0:s1]
        return x

    def behaviour(self, v, fill):
        """Shares of the nonnegative v within each infoset; `fill` where an infoset has none"""
        tot = np.add.reduceat(v[1:], self.start - 1)[self.seq_inf[1:]]
        out = np.zeros(self.n)
        out[1:] = np.where(tot > 0, v[1:] / np.where(tot > 0, tot, 1.0), fill[1:])
        return out

    def values(self, g, allowed=None):
        """Best response: each sequence's value with the best play below, and each infoset's. With `allowed`, only
        allowed sequences may be chosen (an infoset with none is worth -inf and is never entered from an allowed one)"""
        u = g.astype(float).copy()
        V = np.zeros(self.m)
        for k0, k1, s0, s1, off, par in reversed(self.levels):
            w = u[s0:s1] if allowed is None else np.where(allowed[s0:s1], u[s0:s1], -np.inf)
            v = np.maximum.reduceat(w, off)
            V[k0:k1] = v
            if allowed is not None:
                v = np.where(allowed[par], v, 0.0)
            u += np.bincount(par, weights=v, minlength=self.n)
        return u, V

    def uniform(self):
        s = np.ones(self.n)
        s[1:] = 1.0 / self.lens[self.seq_inf[1:]]
        return s


class Game:
    """The payoff matrix A (player 1's gain, chance's reach multiplied in; an explicit 0 is a reachable pair) and both sides"""

    def __init__(self, name, path=None):
        self.name = name
        t0 = time.process_time()
        with tempfile.TemporaryDirectory() as tmp:
            if path is None:
                path = Path(tmp) / "tree.bin"
                subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True, creationflags=BELOW_NORMAL)
            with open(path, "rb") as f:
                assert f.read(8) == b"CFRTREE1"
                name_len, N, E, infosets = np.fromfile(f, "<u8", 4).tolist()
                f.seek(40 + name_len)
                nodes = np.fromfile(f, NODE, N)
                children = np.fromfile(f, "<u4", E)
                chance = np.fromfile(f, "<f8", E)
        self.nodes = N
        kind, edges, info = nodes["kind"].copy(), nodes["edges"].astype(np.int64), nodes["infoset"].astype(np.int64)
        value = nodes["value"].copy()
        del nodes
        first = np.concatenate([[0], np.cumsum(edges)[:-1]])
        dec = kind >= 2
        nact = np.zeros(infosets, dtype=np.int64)
        nact[info[dec]] = edges[dec]
        base = np.concatenate([[0], np.cumsum(nact)])       # raw key of (infoset, action): base[infoset] + action
        owner = np.full(infosets, -1, dtype=np.int64)
        lo, hi = np.full(infosets, np.iinfo(np.int64).max), np.full(infosets, -1, dtype=np.int64)
        cur, last, reach = np.array([0]), np.full((1, 2), -1, dtype=np.int64), np.array([1.0])
        T = []
        while len(cur):
            k = kind[cur]
            t = k == 0
            if t.any():
                T.append((last[t], reach[t] * value[cur[t]]))
            d = k >= 2
            for p in (0, 1):
                q = k == 2 + p
                if q.any():
                    i, l = info[cur[q]], last[q, p] + 1
                    owner[i] = p
                    np.minimum.at(lo, i, l)
                    np.maximum.at(hi, i, l)
            keep = ~t
            cur, last, reach, k = cur[keep], last[keep], reach[keep], k[keep]
            if not len(cur):
                break
            c = edges[cur]
            src = np.repeat(np.arange(len(cur)), c)
            act = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
            e = first[cur][src] + act
            ks = k[src]
            nr = np.where(ks == 1, reach[src] * chance[e], reach[src])
            nl = last[src]
            for p in (0, 1):
                q = ks == 2 + p
                nl[q, p] = base[info[cur[src[q]]]] + act[q]
            ok = nr > 0
            cur, last, reach = children[e[ok]].astype(np.int64), nl[ok], nr[ok]
        seen = owner >= 0
        assert np.array_equal(lo[seen], hi[seen]), "imperfect recall"
        inf_of = np.repeat(np.arange(infosets), nact)        # raw key -> infoset
        self.side, raw = [], []
        for p in (0, 1):
            ids = np.flatnonzero(owner == p)
            pos = np.full(infosets, -1, dtype=np.int64)
            pos[ids] = np.arange(len(ids))
            par = lo[ids] - 1
            pinf = np.where(par < 0, -1, pos[inf_of[np.maximum(par, 0)]])
            pact = np.where(par < 0, 0, par - base[inf_of[np.maximum(par, 0)]])
            sd = Side(ids, nact[ids], pinf, pact)
            self.side.append(sd)
            m = np.full(len(inf_of) + 1, -1, dtype=np.int64)  # raw key + 1 -> sequence
            m[0] = 0
            for off in range(int(nact[ids].max()) if len(ids) else 0):
                h = sd.lens > off
                m[base[sd.ids[h]] + off + 1] = sd.start[h] + off
            raw.append(m)
        s = np.concatenate([a for a, _ in T])
        v = np.concatenate([b for _, b in T])
        A = sp.coo_matrix((v, (raw[0][s[:, 0] + 1], raw[1][s[:, 1] + 1])), shape=(self.side[0].n, self.side[1].n))
        self.A = A.tocsr()                                   # sums duplicates, keeps explicit zeros
        self.AT = self.A.T.tocsr()
        self.terminals = len(v)
        term = value[kind == 0]
        self.range = float(term.max() - term.min())
        self.pattern = sp.csr_matrix((np.ones(self.A.nnz), self.A.indices, self.A.indptr), self.A.shape)
        self.patternT = self.pattern.T.tocsr()
        self.seconds = time.process_time() - t0

    def gradient(self, p, other):
        return self.A @ other if p == 0 else -(self.AT @ other)

    def nash_conv(self, plans):
        """Over the payoff range"""
        tot = 0.0
        for p in (0, 1):
            tot += self.side[p].values(self.gradient(p, plans[1 - p]))[0][0]
        return tot / self.range

    def sequences(self):
        return self.side[0].n + self.side[1].n


# ---------------------------------------------------------------- restricted sets


def close(game, on, prefer=None):
    """Make masks a restricted set: parents in, and one allowed action wherever the parent is in. The action is the
    one with the most weight in `prefer` (per player, per sequence), or the first"""
    out = []
    for p in (0, 1):
        sd = game.side[p]
        o = on[p].copy()
        o[0] = True
        for k0, k1, s0, s1, off, par in reversed(sd.levels):
            hit = np.logical_or.reduceat(o[s0:s1], off)
            o[par[hit]] = True
        for k0, k1, s0, s1, off, par in sd.levels:
            o[s0:s1] &= o[sd.seq_parent[s0:s1]]
            miss = np.flatnonzero(o[par] & ~np.logical_or.reduceat(o[s0:s1], off)) + k0
            for k in miss:
                a, b = sd.start[k], sd.start[k] + sd.lens[k]
                o[a + (int(np.argmax(prefer[p][a:b])) if prefer is not None else 0)] = True
        out.append(o)
    return out


def live(game, on):
    """The sequences the restricted program keeps: allowed, with something reachable below"""
    out = []
    for p in (0, 1):
        sd = game.side[p]
        P = game.pattern if p == 0 else game.patternT
        c = (P @ on[1 - p].astype(float)) * on[p]
        alive = np.zeros(sd.n, bool)
        alive[0] = True
        inf_alive = np.zeros(sd.m, bool)
        for k0, k1, s0, s1, off, par in reversed(sd.levels):
            v = np.add.reduceat(c[s0:s1], off)
            inf_alive[k0:k1] = (v > 0) & on[p][par]
            c += np.bincount(par, weights=v, minlength=sd.n)
        # an infoset above a live one is live, so the kept set is closed upwards
        alive[1:] = on[p][1:] & inf_alive[sd.seq_inf[1:]]
        out.append((alive, inf_alive))
    return out


# ---------------------------------------------------------------- the linear program


class LPFailed(Exception):
    pass


def restricted_lp(game, on, method="simplex", time_limit=None, warm=None):
    """Solve the game restricted to `on`. Returns the two plans' weights (per sequence, 0 outside the program), the kept
    infosets, and a record. Columns: player 1's sequences, then player 2's infoset values (the root's first).
    Rows: player 1's constraints, then one per sequence of player 2."""
    t0, c0 = time.perf_counter(), time.process_time()
    kept = live(game, on)
    (a0, i0), (a1, i1) = kept
    sd0, sd1 = game.side
    s0, s1 = np.flatnonzero(a0), np.flatnonzero(a1)
    k0, k1 = np.flatnonzero(i0), np.flatnonzero(i1)
    n0, n1, m0, m1 = len(s0), len(s1), len(k0), len(k1)
    cs0, cs1 = np.full(sd0.n, -1), np.full(sd1.n, -1)
    cs0[s0], cs1[s1] = np.arange(n0), np.arange(n1)
    ck0, ck1 = np.full(sd0.m, -1), np.full(sd1.m, -1)
    ck0[k0], ck1[k1] = np.arange(m0), np.arange(m1)
    # E x = e
    E = sp.coo_matrix((np.concatenate([[1.0], np.ones(n0 - 1), -np.ones(m0)]),
                       (np.concatenate([[0], 1 + ck0[sd0.seq_inf[s0[1:]]], 1 + np.arange(m0)]),
                        np.concatenate([[0], np.arange(1, n0), cs0[sd0.parent[k0]]]))), shape=(1 + m0, n0))
    FT = sp.coo_matrix((np.concatenate([[1.0], np.ones(n1 - 1), -np.ones(m1)]),
                        (np.concatenate([[0], np.arange(1, n1), cs1[sd1.parent[k1]]]),
                         np.concatenate([[0], 1 + ck1[sd1.seq_inf[s1[1:]]], 1 + np.arange(m1)]))), shape=(n1, 1 + m1))
    B = game.A[s0][:, s1].tocsr()
    B.eliminate_zeros()
    top = np.abs(B.data).max() if B.nnz else 1.0
    f = SCALE / top
    G = sp.hstack([-(B.T * f), FT])
    M = sp.vstack([sp.hstack([E, sp.csr_matrix((1 + m0, 1 + m1))]), G]).tocsc()
    M.sort_indices()
    ncol, nrow = M.shape[1], M.shape[0]
    if method == "auto":
        method = "simplex" if nrow < 5000 else "ipm"
    cost = np.zeros(ncol)
    cost[n0] = -1.0                                          # minimise minus the root's value
    lower = np.concatenate([np.zeros(n0), np.full(1 + m1, -np.inf)])
    upper = np.full(ncol, np.inf)
    rl = np.concatenate([[1.0], np.zeros(m0), np.full(n1, -np.inf)])
    ru = np.concatenate([[1.0], np.zeros(m0), np.zeros(n1)])
    h = hc._Highs()
    for k, v in (("output_flag", False), ("threads", 1), ("parallel", "off"), ("primal_feasibility_tolerance", 1e-10),
                 ("dual_feasibility_tolerance", 1e-10), ("small_matrix_value", 1e-12), ("solver", method)):
        h.setOptionValue(k, v)
    if time_limit:
        h.setOptionValue("time_limit", float(time_limit))
    lp = hc.HighsLp()
    lp.num_col_, lp.num_row_ = ncol, nrow
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, np.where(np.isinf(lower), -hc.kHighsInf, lower), np.full(ncol, hc.kHighsInf)
    lp.row_lower_, lp.row_upper_ = np.where(np.isinf(rl), -hc.kHighsInf, rl), ru
    a = lp.a_matrix_
    a.format_, a.num_col_, a.num_row_ = hc.MatrixFormat.kColwise, ncol, nrow
    a.start_, a.index_, a.value_ = M.indptr.astype(np.int32), M.indices.astype(np.int32), M.data
    h.passModel(lp)
    t1 = time.perf_counter()
    rec = {"method": method, "rows": nrow, "cols": ncol, "nnz": M.nnz, "lp_seqs": n0 + n1, "set_seqs": int(on[0].sum() + on[1].sum()), "build_s": t1 - t0}
    h.run()
    st = h.getModelStatus()
    info = h.getInfo()
    rec.update({"solver_s": time.perf_counter() - t1, "simplex_iters": int(info.simplex_iteration_count), "status": h.modelStatusToString(st)})
    if st != hc.HighsModelStatus.kOptimal:
        rec.update({"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0})
        raise LPFailed(rec)
    t2 = time.perf_counter()
    basis = h.getBasis()
    bc = np.fromiter((s == hc.HighsBasisStatus.kBasic for s in basis.col_status), bool, ncol)
    br = np.fromiter((s == hc.HighsBasisStatus.kBasic for s in basis.row_status), bool, nrow)
    C, R = np.flatnonzero(bc), np.flatnonzero(~br)
    rec["refined"] = False
    sol = h.getSolution()
    z, y = np.array(sol.col_value), -np.array(sol.row_dual)
    if len(C) == len(R):
        K = M[R][:, C].tocsc()
        try:
            lu = splu(K)
            rhs, crhs = ru[R], -cost[C]                       # tight rows sit at their upper side (the equalities at either)
            zb, yb = lu.solve(rhs), lu.solve(crhs, trans="T")
            for _ in range(2):
                zb += lu.solve(rhs - K @ zb)
                yb += lu.solve(crhs - K.T @ yb, trans="T")
            if np.isfinite(zb).all() and np.isfinite(yb).all():
                z, y = np.zeros(ncol), np.zeros(nrow)
                z[C], y[R] = zb, yb
                rec["refined"] = True
        except RuntimeError:
            pass
    x, w = z[:n0], y[1 + m0:]
    rec["clipped"] = float(max(0.0, -x.min(), -w.min()))
    X, Y = np.zeros(sd0.n), np.zeros(sd1.n)
    X[s0], Y[s1] = np.maximum(x, 0.0), np.maximum(w, 0.0)
    rec["value"] = float(z[n0] / f / game.range)
    rec.update({"refine_s": time.perf_counter() - t2, "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0})
    return [X, Y], kept, rec


# ---------------------------------------------------------------- the loop


def first_fill(game):
    """Fill weights that prefer an infoset's first action"""
    out = []
    for sd in game.side:
        w = np.zeros(sd.n)
        w[0] = 1.0
        w[1:] = 1.0 / (1 + np.arange(1, sd.n) - sd.start[sd.seq_inf[1:]]) ** 8
        out.append(w)
    return out


def complete(game, on, weights, kept, fill, how):
    """The restricted solution as a strategy at every allowed infoset: the program's where it plays, else (a dead infoset,
    or one the solution never reaches) `fill` cut to the allowed actions. how = "run": in fill's proportions; "first":
    all on the allowed action with the most fill. Returns full plans."""
    plans = []
    for p in (0, 1):
        sd = game.side[p]
        w = np.where(on[p], fill[p], 0.0)
        if how == "first":
            big = np.maximum.reduceat(w[1:], sd.start - 1)[sd.seq_inf[1:]]
            w[1:] = np.where((w[1:] == big) & (big > 0), 1.0, 0.0)
        u = np.where(on[p], 1.0, 0.0)
        w = sd.behaviour(w, sd.behaviour(u, np.zeros(sd.n)))
        s = sd.behaviour(weights[p], w)
        plans.append(sd.plan(s))
    return plans


def violations(game, on, plans):
    """Per player: sequence values and infoset values under a full best response, and under the best allowed play"""
    out = []
    for p in (0, 1):
        g = game.gradient(p, plans[1 - p])
        out.append((*game.side[p].values(g), *game.side[p].values(g, on[p])))
    return out


def repair(game, on, vals, rule, tol):
    """The next restricted set, and how many actions were violated (over TOL of the range) and added"""
    new, added, violated = [], 0, 0
    for p in (0, 1):
        sd = game.side[p]
        u, V, ur, Vr = vals[p]
        o = on[p]
        at = sd.seq_inf[1:]
        # what each infoset's value must exceed to raise the player's total: need[root infosets] = the allowed value
        need = np.full(sd.m, np.inf)
        bad = np.zeros(sd.n, bool)
        want = np.zeros(sd.n, bool)
        want[0] = True
        over = np.full(sd.n, np.inf)                         # how far below its full value a wanted sequence may fall
        over[0] = np.inf
        for k0, k1, s0, s1, off, par in sd.levels:
            in_ = want[par] & o[par]
            need[k0:k1] = np.where(in_, np.maximum(Vr[k0:k1], V[k0:k1] - over[par]), np.inf)
            n = np.repeat(need[k0:k1], sd.lens[k0:k1])
            want[s0:s1] = u[s0:s1] > n + tol
            over[s0:s1] = np.where(want[s0:s1], u[s0:s1] - n, 0.0)
        bad = want & ~o
        violated += int(bad.sum())
        # the best action per infoset (allowed first, if within the tolerance of the best)
        best = u.copy()
        best[1:] += np.where(o[1:], tol, 0.0)
        top = np.maximum.reduceat(best[1:], sd.start - 1)
        isbest = np.zeros(sd.n, bool)
        isbest[1:] = best[1:] == top[at]
        lead = np.zeros(sd.n, bool)                          # one leader per infoset
        idx = np.flatnonzero(isbest)
        _, firsts = np.unique(sd.seq_inf[idx], return_index=True)
        lead[idx[firsts]] = True
        o2 = o.copy()
        if rule == "path":
            on_path = np.zeros(sd.n, bool)
            on_path[0] = True
            for k0, k1, s0, s1, off, par in sd.levels:
                on_path[s0:s1] = lead[s0:s1] & on_path[sd.seq_parent[s0:s1]]
            o2 |= on_path
        elif rule == "best":
            o2 |= bad & lead
        elif rule == "all":
            o2 |= bad
        else:
            raise ValueError(rule)
        for k0, k1, s0, s1, off, par in sd.levels:           # open what lies below with the best response's action
            miss = o2[par] & ~np.logical_or.reduceat(o2[s0:s1], off)
            o2[s0:s1] |= np.repeat(miss, sd.lens[k0:k1]) & lead[s0:s1]
        added += int(o2.sum() - o.sum())
        new.append(o2)
    return new, violated, added


def loop(game, on, rule="best", fill=None, how="run", method="simplex", max_rounds=400, time_limit=None, lp_limit=None, stop=None):
    """Solve, add the violated actions, solve again, until none is violated. Returns the final plans, the final set and
    one record a solve (round 0 is the first). `stop`: end as soon as NashConv is at most this"""
    fill = fill or first_fill(game)
    rows, t0 = [], time.perf_counter()
    plans = None
    for r in range(max_rounds + 1):
        try:
            weights, kept, rec = restricted_lp(game, on, method, lp_limit)
        except LPFailed as e:
            rows.append({"round": r, "nc": np.nan, "violated": -1, "added": 0, **e.args[0]})
            return plans, on, rows
        t1, c1 = time.perf_counter(), time.process_time()
        plans = complete(game, on, weights, kept, fill, how)
        vals = violations(game, on, plans)
        nc = (vals[0][0][0] + vals[1][0][0]) / game.range
        inner = (vals[0][2][0] + vals[1][2][0]) / game.range
        new, violated, added = repair(game, on, vals, rule, TOL * game.range)
        rec.update({"round": r, "nc": float(nc), "nc_restricted": float(inner), "violated": violated, "added": added,
                    "support": int((plans[0] > 0).sum() + (plans[1] > 0).sum())})
        rec["wall_s"] += time.perf_counter() - t1
        rec["cpu_s"] += time.process_time() - c1
        rows.append(rec)
        if violated == 0 or (stop is not None and nc <= stop) or (time_limit and time.perf_counter() - t0 > time_limit):
            break
        on = new
    return plans, on, rows


def full_set(game):
    return [np.ones(sd.n, bool) for sd in game.side]


def pure_set(game):
    """Every infoset's first action, from the root down"""
    return close(game, [np.eye(1, sd.n, dtype=bool)[0] for sd in game.side])


def random_set(game, sizes, rng):
    """A random restricted set with (about) the given number of sequences per player: a random pure strategy, then random
    actions at its open infosets, each with a random action wherever it opens a new infoset"""
    out = []
    for p in (0, 1):
        sd = game.side[p]
        kids = [[] for _ in range(sd.n)]
        for k in range(sd.m):
            kids[sd.parent[k]].append(k)
        o = np.zeros(sd.n, bool)
        o[0] = True
        size, cand = 1, []

        def open_below(s):
            nonlocal size
            todo = list(kids[s])
            while todo:
                k = todo.pop()
                seqs = sd.start[k] + rng.permutation(sd.lens[k])
                o[seqs[0]] = True
                size += 1
                cand.extend(int(q) for q in seqs[1:])
                todo.extend(kids[seqs[0]])
        open_below(0)
        while size < sizes[p] and cand:
            j = int(rng.integers(len(cand)))
            cand[j], cand[-1] = cand[-1], cand[j]
            s = cand.pop()
            o[s] = True
            size += 1
            open_below(s)
        out.append(o)
    return out


# ---------------------------------------------------------------- two more readings of a set


def holds(game, on, value, method="simplex"):
    """Per player: how much of the game's value (`value`, player 1's, over the range) it loses when it is held to its set and
    the opponent is free. 0 means the set holds an equilibrium strategy. Also the NashConv of the two one-sided
    strategies together (0 exactly when both sets hold one), and the sizes"""
    out, plans, size = [], [], 0
    fill = first_fill(game)
    for p in (0, 1):
        mask = [on[0], np.ones(game.side[1].n, bool)] if p == 0 else [np.ones(game.side[0].n, bool), on[1]]
        weights, kept, rec = restricted_lp(game, mask, method)
        x = complete(game, mask, weights, kept, fill, "first")
        plans.append(x[p])
        g = game.gradient(1 - p, x[p])                       # what the free opponent gets against it
        got = -game.side[1 - p].values(g)[0][0] / game.range
        out.append((value if p == 0 else -value) - got)
        size += rec["lp_seqs"]
    return out, game.nash_conv(plans), size


def nearest_dense(game, on, plans):
    """The plans on the set, nearest to `plans` (least squares), at which every allowed action of the opponent is worth the
    same at its infoset, by a dense singular value decomposition. Negative entries are clipped. Returns plans, the largest
    change and the seconds. `nearest` does the same with sparse factorisations; the check compares them"""
    t0 = time.perf_counter()
    sig = [game.side[p].behaviour(np.where(on[p], plans[p], 0.0), np.where(on[p], 1.0, 0.0)) for p in (0, 1)]
    kept = live(game, on)
    base = [game.side[p].plan(sig[p]) for p in (0, 1)]
    new, moved = [], 0.0
    for p in (0, 1):
        q = 1 - p
        sp_, sq = game.side[p], game.side[q]
        cols = np.flatnonzero(on[p])
        g = (-(game.AT[:, cols]) if p == 0 else game.A[:, cols]).toarray()     # what q's sequences earn, per unit of p's
        u, r = g, np.zeros_like(g)
        s = sig[q]
        for k0, k1, s0, s1, off, par in reversed(sq.levels):
            v = np.add.reduceat(s[s0:s1, None] * u[s0:s1], off, axis=0)
            r[s0:s1] = u[s0:s1] - np.repeat(v, sq.lens[k0:k1], axis=0)
            np.add.at(u, par, v)
        rows = kept[q][0].copy()
        rows[0] = False
        G = r[rows]
        ks = np.unique(sp_.seq_inf[cols[cols > 0]])
        E = np.zeros((len(ks) + 1, len(cols)))
        pos = np.full(sp_.n, -1)
        pos[cols] = np.arange(len(cols))
        E[0, 0] = 1.0
        row = np.searchsorted(ks, sp_.seq_inf[cols[1:]])
        E[row + 1, np.arange(1, len(cols))] = 1.0
        E[np.arange(len(ks)) + 1, pos[sp_.parent[ks]]] = -1.0
        x = base[p][cols]
        scale = max(np.abs(G).max(initial=0.0), 1e-300)
        M = np.vstack([G / scale, E])
        rhs = -np.concatenate([G @ x / scale, E @ x - np.eye(1, len(E))[0]])
        dx = np.linalg.lstsq(M, rhs, rcond=1e-12)[0]
        moved = max(moved, float(np.abs(dx).max()))
        y = np.zeros(sp_.n)
        y[cols] = np.maximum(x + dx, 0.0)
        new.append(sp_.plan(sp_.behaviour(y, sig[p])))
    return new, moved, time.perf_counter() - t0


def nearest(game, on, plans, delta=1e-11, steps=30):
    """`nearest_dense` for games of any size. For player p: minimise |x - x0|^2 subject to E x = e and, for every kept
    sequence s of the opponent, (what s earns against x) = v(s's infoset) - sum of v over the infosets below s. The optimality system
    is factorised once with 1e-11 on its zero diagonals, and refinement against the true system takes that error out
    (it converges if the conditions can be met; if they cannot, the result scores badly and is of no use)"""
    t0 = time.perf_counter()
    sig = [game.side[p].behaviour(np.where(on[p], plans[p], 0.0), np.where(on[p], 1.0, 0.0)) for p in (0, 1)]
    kept = live(game, on)
    base = [game.side[p].plan(sig[p]) for p in (0, 1)]
    new, moved = [], 0.0
    for p in (0, 1):
        q = 1 - p
        a, b = game.side[p], game.side[q]
        cols = np.flatnonzero(on[p])
        rows = np.flatnonzero(kept[q][0])
        kp = np.unique(a.seq_inf[cols[1:]])
        kq = np.flatnonzero(kept[q][1])
        n, m = len(cols), len(kq) + 1
        pos = np.full(a.n, -1)
        pos[cols] = np.arange(n)
        E = sp.coo_matrix((np.concatenate([[1.0], np.ones(n - 1), -np.ones(len(kp))]),
                           (np.concatenate([[0], 1 + np.searchsorted(kp, a.seq_inf[cols[1:]]), 1 + np.arange(len(kp))]),
                            np.concatenate([[0], np.arange(1, n), pos[a.parent[kp]]]))), shape=(len(kp) + 1, n))
        at = np.full(b.n, -1)
        at[rows] = np.arange(len(rows))
        F = sp.coo_matrix((np.concatenate([[1.0], np.ones(len(rows) - 1), -np.ones(len(kq))]),
                           (np.concatenate([[0], np.arange(1, len(rows)), at[b.parent[kq]]]),
                            np.concatenate([[0], 1 + np.searchsorted(kq, b.seq_inf[rows[1:]]), 1 + np.arange(len(kq))]))), shape=(len(rows), m))
        g = game.AT[rows][:, cols] if p == 0 else game.A[rows][:, cols]
        g = g / max(np.abs(g.data).max(initial=0.0), 1e-300)
        M1, M2 = sp.vstack([g, E]).tocsr(), sp.vstack([-F, sp.csr_matrix((len(kp) + 1, m))]).tocsr()
        c = M1.shape[0]
        K = sp.bmat([[sp.identity(n), None, M1.T], [None, delta * sp.identity(m), M2.T], [M1, M2, -delta * sp.identity(c)]]).tocsc()
        rhs = np.zeros(c)
        rhs[len(rows)] = 1.0
        x0 = base[p][cols]
        x, v, y = x0.copy(), np.zeros(m), np.zeros(c)
        lu = splu(K)
        last = np.inf
        for _ in range(steps):
            r = np.concatenate([x0 - x - M1.T @ y, -(M2.T @ y), rhs - M1 @ x - M2 @ v])
            size = np.abs(r).max()
            if size < 1e-16 or (size > 0.5 * last and size < 1e-14):
                break
            last = size
            d = lu.solve(r)
            if not np.isfinite(d).all():
                break
            x, v, y = x + d[:n], v + d[n:n + m], y + d[n + m:]
        moved = max(moved, float(np.abs(x - x0).max()))
        z = np.zeros(a.n)
        z[cols] = np.maximum(np.nan_to_num(x), 0.0)
        new.append(a.plan(a.behaviour(z, sig[p])))
    return new, moved, time.perf_counter() - t0


# ---------------------------------------------------------------- plain CFR and pdcfr+ on the sequence form


class CFR:
    """Alternating full passes on the payoff matrix: rule "cfr" (regret matching, uniform average) or "pdcfr+" (topic 03's
    `Run`, the same operations). `last` is the strategy the next pass plays, `average` the mean of the plans played"""

    def __init__(self, game, rule="cfr"):
        self.g, self.rule, self.t = game, rule, 0
        self.R = [np.zeros(sd.n) for sd in game.side]
        self.m = [np.zeros(sd.n) for sd in game.side]
        self.sum = [np.zeros(sd.n) for sd in game.side]
        self.red = [sd.start - 1 for sd in game.side]
        self.uni = [sd.uniform() for sd in game.side]

    def match(self, p, v):
        sd = self.g.side[p]
        pos = np.maximum(v[1:], 0.0)
        t = np.add.reduceat(pos, self.red[p])[sd.seq_inf[1:]]
        out = np.empty(sd.n)
        out[0] = 1.0
        out[1:] = np.where(t > 0, pos / np.where(t > 0, t, 1.0), self.uni[p][1:])
        return out

    def regrets(self, p, sigma, g):
        sd = self.g.side[p]
        u, r = g.copy(), np.zeros(sd.n)
        for k0, k1, s0, s1, off, par in reversed(sd.levels):
            v = np.add.reduceat(sigma[s0:s1] * u[s0:s1], off)
            r[s0:s1] = u[s0:s1] - np.repeat(v, sd.lens[k0:k1])
            u += np.bincount(par, weights=v, minlength=sd.n)
        return r

    def step(self):
        g, plus = self.g, self.rule == "pdcfr+"
        self.t += 1
        t = self.t
        if plus and t > 1:
            f = (t - 1) ** 2.3 / ((t - 1) ** 2.3 + 1.0)
            self.R = [r * f for r in self.R]
        sig = [self.match(p, self.R[p] + self.m[p] if plus else self.R[p]) for p in (0, 1)]
        x = [g.side[p].plan(sig[p]) for p in (0, 1)]
        for p in (0, 1):
            self.sum[p] += x[p]
            r = self.regrets(p, sig[p], g.gradient(p, x[1 - p]))
            self.R[p] = np.maximum(self.R[p] + r, 0.0) if plus else self.R[p] + r
            self.m[p] = r
            sig[p] = self.match(p, self.R[p] + r if plus else self.R[p])
            x[p] = g.side[p].plan(sig[p])

    def last(self):
        f = self.t ** 2.3 / (self.t ** 2.3 + 1.0) if self.t else 1.0
        return [self.match(p, self.R[p] * f + self.m[p] if self.rule == "pdcfr+" else self.R[p]) for p in (0, 1)]

    def average(self):
        """The average's plans"""
        return [s / max(self.t, 1) for s in self.sum]


# ---------------------------------------------------------------- checks


def check():
    import importlib.util
    lower_priority()
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    spec = importlib.util.spec_from_file_location("t18_map", ROOT / "experiments" / "t18_map.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["t18_map"] = M
    spec.loader.exec_module(M)
    t03 = M.t03
    say("experiments/t22_solve.py check")
    say(f"binary {LAB}")
    say()
    say("1. This file's loader against analysis/equilibria.py's SequenceForm: payoffs per pair of sequences, constraints, range.")
    say("2. Full LP: this file's one refined program against SequenceForm.solve (scipy, tolerance 1e-7) for both players. NashConv of the")
    say("   refined plans in the full game, by this file and by topic 03's engine; the lab's double-double evaluator is used in t22_runs.py.")
    say("3. The loop from one pure profile (each repair rule) and from 5 random sets: every end must have no violated action, the full")
    say("   game's value, and NashConv under 1e-12.")
    worst = 0.0
    for name in ["kuhn", "rps", "kuhn:5", "leduc:cap=1", "duel:seed=9", "duel:seed=62", "matrix:seed=27", "signal:seed=1", "goofspiel:3",
                 "kuhn:6+mistake:15:1:308", "leduc", "duel:seed=38", "liars-dice:sides=3:dice=1-1", "leduc+skew:2:883+drop:0.25:838"]:
        g = Game(name)
        old = t03.build(name, t03.export(name))
        eng = t03.Engine(old)
        maps = []
        for p in (0, 1):
            sd = g.side[p]
            m = np.zeros(sd.n, dtype=np.int64)               # this file's sequence -> SequenceForm's
            for (inf, k), s in ((k, s) for k, s in old.sf.seqs[p].items() if k is not None):
                m[sd.start[sd.where[inf]] + k] = s
            maps.append(m)
        same_size = all(g.side[p].n == len(old.sf.seqs[p]) for p in (0, 1))
        D = old.sf.matrix(0).tocsr()[maps[0]][:, maps[1]] - g.A
        par_ok = all(old.sf.parent[p][int(g.side[p].ids[k])] == maps[p][g.side[p].parent[k]] for p in (0, 1) for k in range(g.side[p].m))
        plans, on, rows = loop(g, full_set(g), max_rounds=0)
        v = [old.sf.solve(p)[0] / g.range for p in (0, 1)]
        back = [np.empty(g.side[p].n) for p in (0, 1)]
        for p in (0, 1):
            back[p][maps[p]] = plans[p]
        nc2 = old.nash_conv(back) / old.range
        say(f"  {name}: {g.side[0].n}+{g.side[1].n} sequences, equal sizes {same_size}, parents {par_ok}, range {g.range == old.range}, "
            f"payoffs differ by {np.abs(D.data).max(initial=0.0):.1e}; value {rows[0]['value']:+.12f}, "
            f"against the old LPs {abs(rows[0]['value'] - v[0]):.1e} {abs(rows[0]['value'] + v[1]):.1e}; "
            f"NashConv {rows[0]['nc']:.1e} (topic 03's {nc2:.1e}), refined {rows[0]['refined']}, clipped {rows[0]['clipped']:.1e}, violated {rows[0]['violated']}")
        assert same_size and par_ok and np.abs(D.data).max(initial=0.0) < 1e-12 and rows[0]["nc"] < 1e-12
        for rule in ("cfr", "pdcfr+"):
            a, b = CFR(g, rule), t03.Run(eng, rule)
            for _ in range(200):
                a.step()
                b.step()
            far = 0.0
            for p, (x, y) in enumerate(zip([g.side[p].plan(s) for p, s in enumerate(a.last())], b.plans())):
                y = eng.to_original(p, y)[maps[p]]
                far = max(far, np.abs(x - y).max())
            say(f"     {rule}: 200 passes here against topic 03's engine, plans differ by at most {far:.1e}")
        value = rows[0]["value"]
        res = []
        rng = np.random.default_rng(22)
        starts = [("pure", r, pure_set(g)) for r in ("path", "best", "all")]
        size = [max(2, int(0.4 * sd.n)) for sd in g.side]
        starts += [("random", "best", random_set(g, size, rng)) for _ in range(5)]
        for what, r, s in starts:
            assert all(np.array_equal(a, b) for a, b in zip(s, close(g, s)))
            pl, on, rows = loop(g, s, r, how="first")
            e = rows[-1]
            res.append(f"{what}/{r} {len(rows) - 1} rounds, {e['set_seqs']}/{g.sequences()}")
            gap = abs(e["value"] - value)
            worst = max(worst, e["nc"], gap)
            assert e["violated"] == 0 and e["nc"] < 1e-12 and gap < 1e-12, (name, what, r, e, value)
        say("     loop: " + "; ".join(res))
    say(f"  largest NashConv or value gap over all loops: {worst:.1e}")
    say("4. The nearest point: sparse factorisation against the dense least squares, on the last iterate's support (above 1e-6) along pdcfr+.")
    say("   Per try: NashConv of the iterate, of the dense and of the sparse point, and the largest difference of their plans; and `holds`: how much")
    say("   each player loses when held to that support while the opponent is free. An exact point is only possible if both lose nothing.")
    for name in ["duel:seed=9", "duel:seed=38", "matrix:seed=27", "leduc:cap=1", "signal:seed=1", "leduc", "signal:seed=49"]:
        g = Game(name)
        value = loop(g, full_set(g), max_rounds=0)[2][0]["value"]
        r = CFR(g, "pdcfr+")
        res = []
        for t in (100, 1000, 3000, 10000):
            while r.t < t:
                r.step()
            s = r.last()
            x = [g.side[p].plan(v) for p, v in enumerate(s)]
            on = close(g, [v > 1e-6 for v in x], prefer=s)
            a, b = nearest_dense(g, on, x)[0], nearest(g, on, x)[0]
            na, nb = g.nash_conv(a), g.nash_conv(b)
            gaps = holds(g, on, value)[0]
            res.append(f"{t}: {g.nash_conv(x):.0e} -> {na:.0e}, {nb:.0e} (differ {max(np.abs(u - v).max() for u, v in zip(a, b)):.0e}; lose {max(gaps[0], 0):.0e}, {max(gaps[1], 0):.0e})")
            assert (na <= 1e-12) == (nb <= 1e-12), (name, t, na, nb)
            assert nb > 1e-12 or max(gaps) <= 1e-12, (name, t, nb, gaps)
        say(f"  {name}: " + "; ".join(res))
    RESULTS.joinpath("t22-check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        raise SystemExit(__doc__)
