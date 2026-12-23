"""Topic 26: re-solving one turn at a time on games with exact answers

    python experiments/t26_turns.py       compile t26_core.cpp (the runs are in t26_runs.py)

A turn is a decision and the other player's next one; chance ends it. After it both players go on with the starting policy pi0, so an entry
(history at the turn's start, first move, reply) is worth pi0's exact value of what follows. All turns are solved separately and all answers
are played together. Payoffs are scaled to a range of 2.

    anchored   every infoset maximises its value minus KL(sigma || pi0) / eta, both players at once
    gadget     the same, but the opponent may first opt out for its pi0 value at what it knows at the turn's start (half the anchor's mass);
               one game per solving player
    free       no anchor and no opt-out: an exact equilibrium of the turn, by linear programs, ties broken at random
"""
import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import equilibria  # noqa: E402
import t08_noise  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t26")
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t20/bin/lab-814bb49+t20.exe"
DLL = HOME / "bin" / "t26_core.dll"
IDLE = 0x40
FLOOR = 1e-12
HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def build():
    DLL.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-O2", "-march=native", "-Wall", "-shared", "-static", "-o", str(DLL), str(ROOT / "experiments" / "t26_core.cpp")], check=True)


_dll = None


def core(name, *args):
    global _dll
    if _dll is None:
        _dll = ctypes.CDLL(str(DLL))
    out = []
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous and a.dtype in (np.int32, np.int64, np.float64), a.dtype
            out.append(ctypes.c_void_p(a.ctypes.data))
        else:
            out.append(ctypes.c_double(a) if isinstance(a, float) else ctypes.c_int32(a))
    f = getattr(_dll, name)
    f.restype = None
    f(*out)


i4 = lambda a: np.ascontiguousarray(a, np.int32)
i8 = lambda a: np.ascontiguousarray(a, np.int64)


class Turns:
    """The turn games' shape: roots, first moves (acts), entries. See t26_core.cpp"""

    def __init__(self, t):
        n, kind, par, inf = t.n, t.kind.tolist(), t.parent.tolist(), t.infoset.tolist()
        first, ned, child, slot, in_edge = t.first.tolist(), t.nedges.tolist(), t.echild.tolist(), t.slot.tolist(), t.in_edge.tolist()
        role, last, since, wait = [-1] * n, [(-1, -1)] * n, [((), ())] * n, [(0, 0)] * n
        for i in range(n):
            reply = False
            if i:
                q = par[i]
                k = kind[q]
                last[i], since[i], wait[i] = last[q], since[q], wait[q]
                if k == 1:
                    e = in_edge[i] - first[q]
                    since[i] = tuple(s + (e,) for s in since[i])
                elif k >= 2:
                    o = k - 2
                    last[i] = (slot[in_edge[i]], last[i][1]) if o == 0 else (last[i][0], slot[in_edge[i]])
                    since[i] = ((), since[i][1]) if o == 0 else (since[i][0], ())
                    wait[i] = tuple(0 if p == o else wait[i][p] + (role[q] == 0) for p in (0, 1))
                    reply = role[q] == 0 and kind[i] >= 2 and kind[i] != k
            if kind[i] >= 2:
                role[i] = int(reply)
        self.root = np.array([i for i in range(n) if role[i] == 0], dtype=np.int64)
        lo, hi = np.full(t.NI, 9), np.full(t.NI, -1)
        d = np.nonzero(t.dec)[0]
        ro = np.array(role)[d]
        np.minimum.at(lo, t.infoset[d], ro)
        np.maximum.at(hi, t.infoset[d], ro)
        assert (lo == hi).all(), "an infoset moves first in one history and replies in another"
        self.role = lo

        # the opponent's next infosets below a node, for the turns in which it has no reply
        memo = {}

        def after(i, o):
            if (i, o) not in memo:
                memo[i, o] = frozenset((inf[i],)) if kind[i] == 2 + o else frozenset().union(*(after(c, o) for c in child[first[i]:first[i] + ned[i]]))
            return memo[i, o]

        up, name = [], {}

        def find(x):
            while up[x] != x:
                up[x] = up[up[x]]
                x = up[x]
            return x

        pl, I, K, f, J, af, sa, sb, post = [], [], [], [0], [], [0], [], [], []
        self.lost = 0
        for h in self.root.tolist():
            p = kind[h] - 2
            o = 1 - p
            pl.append(p)
            I.append(inf[h])
            js = set()
            for e in range(first[h], first[h] + ned[h]):
                c = child[e]
                sa.append(slot[e])
                if kind[c] == 2 + o:
                    J.append(inf[c])
                    js.add(inf[c])
                    for x in range(first[c], first[c] + ned[c]):
                        sb.append(slot[x])
                        post.append(child[x])
                else:
                    J.append(-1)
                    sb.append(-1)
                    post.append(c)
                af.append(len(post))
            f.append(len(J))
            keys = [("reply", j) for j in js] or [("later", wait[h][o], last[h][o], j) for j in after(h, o)] or [("done", last[h][o], since[h][o])]
            self.lost += keys[0][0] == "done" and last[h][o] < 0
            ids = []
            for k in keys:
                if k not in name:
                    name[k] = len(up)
                    up.append(len(up))
                ids.append(find(name[k]))
            for x in ids[1:]:
                up[find(x)] = find(ids[0])
            K.append(ids[0])
        K = np.unique([find(k) for k in K], return_inverse=True)[1]
        self.pl, self.I, self.K, self.first, self.J, self.afirst = i4(pl), i4(I), i4(K), i8(f), i4(J), i8(af)
        self.sa, self.sb, self.post = np.array(sa), np.array(sb), np.array(post)
        # when the opponent is in the turn's first seat its class is its infoset, for the game in which the other player solves
        self.NK = int(K.max()) + 1
        self.act = np.repeat(np.arange(len(J)), np.diff(self.afirst))                 # each entry's act
        self.aroot = np.repeat(np.arange(len(I)), np.diff(self.first))                # each act's root
        self.eroot = self.aroot[self.act]


class Game:
    def __init__(self, source, scale=2.0, copy=0):
        """copy > 0: every payoff times its own 1 + 1e-13 u, which breaks exact ties"""
        if isinstance(source, (str, Path)) and Path(source).is_file():
            raw = equilibria.load(source)
        else:
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run([LAB, "export", str(source), d + "/t"], capture_output=True, text=True, creationflags=IDLE)
                assert r.returncode == 0, r.stderr[:300]
                raw = equilibria.load(d + "/t")
        t = self.t = t08_noise.Tree(raw)
        if copy:
            u = 1 + 1e-13 * np.random.default_rng(copy).uniform(-1, 1, t.n)
            t.value, t.leaf = t.value * u, t.leaf * u
        f = scale / t.range
        t.value, t.leaf, t.range = t.value * f, t.leaf * f, scale
        self.turns = Turns(t)
        self.off = i8(np.concatenate([t.off, [t.NS]]))
        self.nact = i4(t.nact)
        real = np.where(t.dec & (t.nedges > 1), 1.0, 0.0)
        one = np.ones(len(t.echild))
        self.more = t.up(one, real) > 0                                               # somebody still has a choice at or below the node
        T = self.turns
        some = np.zeros(len(T.root), bool)
        np.logical_or.at(some, np.arange(len(T.root)), t.nact[T.I] > 1)
        np.logical_or.at(some, T.aroot, np.where(T.J >= 0, t.nact[np.maximum(T.J, 0)] > 1, False))
        self.real_root = np.zeros(t.n)
        self.real_root[T.root[some]] = 1
        count = self.real_root.copy()
        for lv in t.levels:
            count[t.echild[lv]] += count[t.eparent[lv]]
        self.real_turns = int(count.max())
        self.args = (t.n, i4(t.kind), i4(np.where(t.dec, t.infoset, 0)), i8(np.concatenate([t.first, [len(t.echild)]])), i4(t.echild),
                     np.ascontiguousarray(t.cprob), np.ascontiguousarray(t.value), t.NI, self.off, self.nact, i4(t.player))

    # ---- policies
    def nc(self, s):
        return self.t.nash_conv(s)

    def cfr(self, steps=100):
        return self.t.cfr(steps)[0]

    def mmd(self, alpha):
        x, info = self.t.uniform(), np.zeros(3)
        core("whole_mmd", *self.args, float(alpha), x, info)
        return x, {"settled": int(info[0]), "off": float(info[1]), "evals": int(info[2])}

    def equilibrium(self, d=1e-6, goal=1e-6, most=128000):
        """The better of last and average by NashConv. `local` is the largest gain of a single infoset's move in the infoset's own units, where the
        opponent comes with more than its slips (reach over 10 d); `slips` counts the other infosets where that gain is over 1e-3"""
        steps, best = 2000, None
        while steps <= most:
            last, avg = self.t.uniform(), np.zeros(self.t.NS)
            core("whole_floor", *self.args, float(d), steps, 0, last, avg)
            for how, x in (("last", last), ("average", avg)):
                loc, o = self.local(x, d), self.opponent(x)
                a = {"steps": steps, "how": how, "nc": self.nc(x), "local": float(loc[o > 10 * d].max()), "slips": int((loc[o <= 10 * d] > 1e-3).sum()),
                     "slip_infosets": int((o <= 10 * d).sum())}
                if best is None or a["nc"] < best[1]["nc"]:
                    best = (x, a)
            if best[1]["nc"] < goal and best[1]["local"] < 1e-5:
                break
            steps *= 4
        return best

    def reach(self, s):
        """Per node: chance's part, player 1's, player 2's"""
        t, pe = self.t, self.t.pe(s)
        return tuple(t.down(np.where(t.eplayer == p, pe, 1.0)) for p in (-1, 0, 1))

    def local(self, s, d=0.0):
        t = self.t
        c, *r = self.reach(s)
        out = np.zeros(t.NI)
        for p in (0, 1):
            g = t.regrets(p, s)
            h = np.nonzero(t.kind == 2 + p)[0]
            o = np.bincount(t.infoset[h], (c * r[1 - p])[h], minlength=t.NI)
            best = np.full(t.NI, -np.inf)
            np.maximum.at(best, t.slot_inf, g)
            gain = (1 - t.nact * d) * best + d * np.bincount(t.slot_inf, g, minlength=t.NI)
            out = np.where((t.player == p) & (o > 0), gain / np.where(o > 0, o, 1), out)
        return out

    def opponent(self, s):
        """Per infoset: the opponent's reach of it, averaged over its histories with chance's weights"""
        t = self.t
        c, *r = self.reach(s)
        h = np.nonzero(t.dec)[0]
        opp = np.where(t.kind[h] == 2, r[1][h], r[0][h])
        return np.bincount(t.infoset[h], c[h] * opp, minlength=t.NI) / np.bincount(t.infoset[h], c[h], minlength=t.NI)

    def onpath(self, s, T=1e-4):
        """Per infoset: both players get there with probability above T under s, chance left out"""
        t = self.t
        c, *r = self.reach(s)
        h = np.nonzero(t.dec)[0]
        own = np.where(t.kind[h] == 2, r[0][h], r[1][h])
        mine = np.zeros(t.NI)
        mine[t.infoset[h]] = own
        return (mine > T) & (self.opponent(s) > T)

    def only(self, s, new, inf):
        return np.where(inf[self.t.slot_inf], new, s)

    # ---- the turn games
    def data(self, s):
        """v per entry, and the reaches at each root"""
        t, T = self.t, self.turns
        v = t.up(t.pe(s), t.leaf)[T.post]
        c, r1, r2 = (x[T.root] for x in self.reach(s))
        return v, c, r1, r2

    def solve(self, s, kind, eta, v=None, weights="post", raw=None, tol=1e-8, iters=100000, lr=1.0, passers=True):
        """passers=False: an opponent with no decision in the turn gets no opt-out (the ML session's rule). raw = 0 / 1: that player's gadget game itself, both players' strategies in it and the classes' chances of not opting out"""
        t, T = self.t, self.turns
        v0, c, r1, r2 = self.data(s)
        v = np.ascontiguousarray(v0 if v is None else v)
        top = np.zeros(t.NI)
        np.maximum.at(top, t.slot_inf, s)
        a = np.maximum(s, FLOOR * top[t.slot_inf])
        logA = np.log(a / np.bincount(t.slot_inf, a, minlength=t.NI)[t.slot_inf])
        own = np.where(T.pl == 0, r1, r2)
        opp = np.where(T.pl == 0, r2, r1)
        out, infos = s.copy(), []
        for mode in ((0,) if kind == "anchored" else (1, 2) if raw is None else (raw + 1,)):
            wI, wJ = c * opp, c * own
            if weights == "prior":                                                    # only the solving player's belief loses the opponent's play
                wI, wJ = np.where(T.pl == mode - 1, c, wI), np.where(T.pl == mode - 1, wJ, c)
            K = np.where(T.pl == mode - 1, T.K, T.NK + T.I) if mode else T.K
            if mode and not passers:
                replies = np.zeros(len(T.root), bool)
                np.logical_or.at(replies, T.aroot, T.J >= 0)
                K = np.where((T.pl == mode - 1) & ~replies, -1, K)
            new, follow, info = s.copy(), np.zeros(T.NK + t.NI), np.zeros(6)
            core("turn_solve", len(T.root), T.pl, T.I, i4(K), T.first, T.J, T.afirst, v, np.ascontiguousarray(wI), np.ascontiguousarray(wJ),
                 t.NI, self.off, self.nact, T.NK + t.NI, logA, np.ascontiguousarray(s), mode, float(eta), float(lr), float(tol), iters, new, follow, info)
            if raw is not None:
                return new, follow
            infos.append(info)
            out = new if mode == 0 else np.where(t.slot_player == mode - 1, new, out)
        x = np.array(infos)
        return out, {"units": int(x[:, 0].sum()), "over": int(x[:, 1].sum()), "gap": float(x[:, 2].max()), "passes": int(x[:, 3].sum()), "most": int(x[:, 4].max()), "newton": int(x[:, 5].sum())}

    def free(self, s, rng, slack=1e-9):
        """Every unit's exact equilibrium with ties broken by a random linear objective. Units that nobody reaches keep s.
        self.slack: how far below its value a unit was allowed to end (wider only where the solver calls the narrow one infeasible)"""
        self.slack = slack
        t, T = self.t, self.turns
        v, c, r1, r2 = self.data(s)
        m = c * r1 * r2
        # units
        up = np.arange(t.NI)

        def find(x):
            while up[x] != x:
                up[x] = up[up[x]]
                x = up[x]
            return x

        for a, j in zip(T.aroot[T.J >= 0], T.J[T.J >= 0]):
            up[find(T.I[a])] = find(j)
        unit = np.unique([find(i) for i in range(t.NI)], return_inverse=True)[1]
        U = unit[T.I]
        mass = np.bincount(U, m, minlength=unit.max() + 1)
        out = s.copy()
        w = (m / np.where(mass[U] > 0, mass[U], 1))[T.eroot]                          # an entry's weight in its unit
        live = mass[unit] > 0
        nI, NS = t.NI, t.NS
        for p in (0, 1):
            g = v if p == 0 else -v
            lead = T.pl[T.eroot] == p                                                 # p moves first in the entry
            hasj = T.sb >= 0
            Je = np.where(hasj, T.J[T.act], 0)
            # variables: p's slots, then one value per opponent infoset; rows: value of the opponent's infoset <= p's payoff under each of its moves
            rows, cols, vals, obj = [], [], [], np.zeros(NS + nI)
            k = lead & hasj                                                           # the opponent replies: row = its slot
            rows.append(T.sb[k]), cols.append(T.sa[T.act[k]]), vals.append(-w[k] * g[k])
            k = lead & ~hasj                                                          # nobody replies: straight into the objective
            np.add.at(obj, T.sa[T.act[k]], w[k] * g[k])
            k = ~lead & hasj                                                          # the opponent moved first: row = its slot
            rows.append(T.sa[T.act[k]]), cols.append(T.sb[k]), vals.append(-w[k] * g[k])
            k = ~lead & ~hasj                                                         # its move alone decides: a constant in that row
            const = np.bincount(T.sa[T.act[k]], w[k] * g[k], minlength=NS)
            theirs = np.nonzero((t.slot_player == 1 - p) & live[t.slot_inf])[0]
            rows.append(theirs), cols.append(NS + t.slot_inf[theirs]), vals.append(np.ones(len(theirs)))
            G = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NS, NS + nI)).tocsr()[theirs]
            b = const[theirs]
            size = np.zeros(nI)                                                       # a rare infoset's value is counted in its own units
            np.maximum.at(size, t.slot_inf[theirs], np.maximum(np.abs(G[:, :NS]).max(1).toarray().ravel(), np.abs(b)))
            oi = np.unique(t.slot_inf[theirs])
            obj[NS + oi] = np.where(size[oi] > 1e-14, size[oi], 0)
            one = np.where(size > 1e-14, size, np.inf)[t.slot_inf[theirs]]
            G, b = G.tocoo(), b / one
            G = coo_matrix((np.where(G.col < NS, G.data / one[G.row], 1.0), (G.row, G.col)), shape=G.shape)
            mine = np.nonzero((t.player == p) & live)[0]
            sl = np.nonzero((t.slot_player == p) & live[t.slot_inf])[0]
            E = coo_matrix((np.ones(len(sl)), (np.searchsorted(mine, t.slot_inf[sl]), sl)), shape=(len(mine), NS + nI))
            lo, hi = np.zeros(NS + nI), np.zeros(NS + nI)
            hi[sl], lo[NS + oi], hi[NS + oi] = 1, -np.inf, np.inf
            for pre in (True, False):
                r = linprog(-obj, A_ub=G, b_ub=b, A_eq=E, b_eq=np.ones(len(mine)), bounds=np.c_[lo, hi], method="highs", options={**HIGHS, "presolve": pre})
                if r.status == 0:
                    break
            assert r.status == 0, r.message
            # each unit keeps its value, then the random objective
            x = r.x
            col_unit = np.concatenate([unit[t.slot_inf], unit])
            nz = np.nonzero(obj)[0]
            us = np.unique(col_unit[nz])
            V = coo_matrix((-obj[nz], (np.searchsorted(us, col_unit[nz]), nz)), shape=(len(us), NS + nI)).tocsr()
            xi = np.zeros(NS + nI)
            xi[sl] = rng.uniform(-1, 1, len(sl))
            for room, pre in ((slack, True), (slack, False), (10 * slack, True), (100 * slack, True), (1000 * slack, True)):
                r = linprog(-xi, A_ub=vstack([G, V]), b_ub=np.concatenate([b, V @ x + room]), A_eq=E, b_eq=np.ones(len(mine)), bounds=np.c_[lo, hi],
                            method="highs", options={**HIGHS, "presolve": pre})
                if r.status == 0:
                    break
            assert r.status == 0, r.message
            self.slack = max(self.slack, room)
            out[sl] = np.maximum(r.x[sl], 0)
        return t.normalise(out)


if __name__ == "__main__":
    build()
