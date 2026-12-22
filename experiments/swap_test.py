"""The swap test: which infosets carry a strategy's exploitability

    python experiments/swap_test.py GAME SIGMA REF [options]     GAME: a lab tree file, or a lab game name
    python experiments/swap_test.py selftest                     against brute force on small lab games

SIGMA and REF are strategies of both players over the tree's action slots (the tree's infosets in order, each
infoset's actions in order): a raw file of little-endian f64 (what pokesim-tabular's f08_export writes), a .npy
file, or `uniform`. A lab game name is exported with the pinned lab binary (--lab EXE to use another).

    --out FILE.csv        the per-infoset table (default: swap_test.csv)
    --exact all|top:K|sample:K|none   which infosets get the exact single swap (default all; `top` by the bound)
    --group FILE          a text file of infoset numbers: also swap them all at once (may be given several times)
    --real                only infosets with two or more actions (the others have fault 0)

Definitions. sigma is the strategy under test, ref the reference (an equilibrium). NashConv(sigma) = BR_1(sigma_2) +
BR_2(sigma_1), in the tree's payoff units (not divided by the range). Player i's row at infoset I only enters
BR_-i(sigma_i), so with sigma[I <- ref] the strategy with I's row replaced:

    fault(I)  = NashConv(sigma) - NashConv(sigma[I <- ref])      exact, the opponent re-optimises
    bound(I)  = the same with the opponent's best response to sigma held fixed. It is linear in I's row, and never
                below the fault, since the re-optimised response is worth at least as much as the held one.
    group     = NashConv(sigma) - NashConv(sigma[G <- ref]) for a set G. Faults need not add up to it.

Reach. `reach_self`: the probability of passing through I when both players play sigma. `reach_br`: the same when I's
player plays sigma and the opponent its best response to sigma (first action at ties). An infoset with reach_br 0 has
bound 0, so its fault is at most 0. `own_reach`: the product of I's player's own probabilities on the way to I.

How. The tree is collapsed to its sequence form: a sparse matrix of chance-weighted payoffs per pair of sequences
(sequence = action slot; one empty sequence per player). A best response is one sparse product and one pass over the
responder's infosets. All single swaps are done together: each swap changes the opponent's sequence values by a sparse
vector, which is carried up the opponent's infosets re-taking every maximum it touches. Cost: about the number of
sequence pairs times the depth, so every infoset of a 19-million-node tree takes under a minute.

As a module: S = SeqForm.from_tree(path) or from_game(name); S.nash_conv(sigma); S.group(sigma, ref, mask);
S.bounds(sigma, ref); S.single_swaps(sigma, ref, infosets); S.reaches(sigma); S.table(sigma, ref).
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import ctypes  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LAB = os.environ.get("SWAP_LAB", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\n10\bin\lab-33aca84+n10.exe")
NONE = 0xFFFFFFFF
NODE = np.dtype([("kind", "u1"), ("edges", "<u4"), ("infoset", "<u4"), ("value", "<f8")])


def lower_priority():
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def expand(starts, counts):
    """Flat indices of the ranges starts[k] .. starts[k] + counts[k], and which k each came from"""
    counts = np.asarray(counts, dtype=np.int64)
    which = np.repeat(np.arange(len(counts)), counts)
    if len(which) == 0:
        return which, which
    within = np.arange(len(which)) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.asarray(starts, dtype=np.int64)[which] + within, which


class SeqForm:
    """A two-player zero-sum game as sequences. Sequence ids: the action slot, then ns (P1's empty one), ns + 1 (P2's)"""

    # ------------------------------------------------------------ building

    @classmethod
    def from_game(cls, game, lab=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.bin"
            subprocess.run([lab or LAB, "export", game, str(path)], check=True, capture_output=True, creationflags=0x4000 if os.name == "nt" else 0)
            return cls.from_tree(path)

    @classmethod
    def from_tree(cls, path):
        with open(path, "rb") as f:
            assert f.read(8) == b"CFRTREE1", f"{path} is not a lab tree file"
            name_len, n, E, NI = (int(v) for v in np.frombuffer(f.read(32), dtype="<u8"))
            f.seek(name_len, 1)
            nodes = np.fromfile(f, dtype=NODE, count=n)
            child = np.fromfile(f, dtype="<u4", count=E)
            chance = np.fromfile(f, dtype="<f8", count=E)
            player = np.fromfile(f, dtype="u1", count=NI).astype(np.int8)
            key = np.fromfile(f, dtype="<u8", count=NI)
        kind, edges, inf, value = (nodes[k].copy() for k in ("kind", "edges", "infoset", "value"))
        del nodes
        nact = np.zeros(NI, dtype=np.int64)
        dec = kind >= 2
        nact[inf[dec]] = edges[dec]
        del dec
        off = np.concatenate([[0], np.cumsum(nact)])
        ns = int(off[-1])
        first = np.concatenate([[0], np.cumsum(edges, dtype=np.int64)[:-1]])
        parent = np.full(NI, -1, dtype=np.int64)  # the player's sequence that leads to the infoset
        deal = np.full(NI, -1, dtype=np.int32)  # the root chance outcome of its first history (-1: root is no chance node)
        rep = np.full(NI, -1, dtype=np.int64)  # its first history (node number)
        histories = np.zeros(NI, dtype=np.int64)
        term = []
        # the tree level by level; only the current level is held
        node = np.zeros(1, dtype=np.int64)
        seq = [np.full(1, ns, dtype=np.int64), np.full(1, ns + 1, dtype=np.int64)]
        w = np.ones(1)
        d = np.full(1, -1, dtype=np.int32)
        level = 0
        while len(node):
            k = kind[node]
            t = k == 0
            if t.any():
                term.append((seq[0][t].astype(np.int32), seq[1][t].astype(np.int32), w[t], value[node[t]], d[t]))
            for p in (0, 1):
                m = np.flatnonzero(k == 2 + p)
                if len(m):
                    i = inf[node[m]]
                    parent[i[::-1]] = seq[p][m[::-1]]
                    assert (parent[i] == seq[p][m]).all(), "imperfect recall"
                    better = np.full(len(m), True)
                    better[:] = (rep[i] < 0) | (node[m] < rep[i])
                    rep[i[better][::-1]] = node[m[better][::-1]]
                    deal[i[better][::-1]] = d[m[better][::-1]]
                    np.add.at(histories, i, 1)
            e, par = expand(first[node], edges[node])
            act = e - first[node][par]
            kp = k[par]
            nd = child[e].astype(np.int64)
            slot = np.where(kp >= 2, off[np.where(kp >= 2, inf[node][par], 0).astype(np.int64)] + act, 0)
            seq = [np.where(kp == 2 + p, slot, seq[p][par]) for p in (0, 1)]
            w = w[par] * np.where(kp == 1, chance[e], 1.0)
            d = np.where(kp == 1, act, -1).astype(np.int32) if level == 0 else d[par]
            node = nd
            level += 1
        s1, s2, w, v, d = (np.concatenate([x[j] for x in term]) for j in range(5))
        order = np.argsort(s1.astype(np.int64) * (ns + 2) + s2, kind="stable")
        s1, s2, w, v = s1[order], s2[order], w[order], v[order]
        new = np.concatenate([[True], (s1[1:] != s1[:-1]) | (s2[1:] != s2[:-1])])
        st = np.flatnonzero(new)
        arrays = dict(player=player, nact=nact, parent=parent, key=key, deal=deal, rep=rep, histories=histories,
                      s1=s1[st], s2=s2[st], pay=np.add.reduceat(w * v, st), mass=np.add.reduceat(w, st),
                      payoff_range=np.array([v.min(), v.max()]), sizes=np.array([n, len(w)]))
        return cls(arrays)

    def __init__(self, a):
        self.arrays = a
        self.player, self.nact, self.parent, self.key, self.deal = a["player"], a["nact"], a["parent"], a["key"], a["deal"]
        self.NI = len(self.player)
        self.off = np.concatenate([[0], np.cumsum(self.nact)])
        ns = self.ns = int(self.off[-1])
        self.seq_inf = np.concatenate([np.repeat(np.arange(self.NI), self.nact), [-1, -1]])
        self.seq_player = np.concatenate([self.player[self.seq_inf[:-2]], [0, 1]])
        self.range = float(a["payoff_range"][1] - a["payoff_range"][0])
        self.real = self.nact >= 2
        # own depth: how many own decisions come before (every infoset on the way counts, forced ones too)
        depth = np.full(self.NI, -1, dtype=np.int64)
        root = self.parent >= ns
        depth[root] = 0
        while (depth < 0).any():
            todo = np.flatnonzero(depth < 0)
            up = depth[self.seq_inf[self.parent[todo]]]
            assert (up >= 0).any()
            depth[todo[up >= 0]] = up[up >= 0] + 1
        self.depth = depth
        self.seq_depth = np.concatenate([depth[self.seq_inf[:-2]], [-1, -1]])
        # per (player, depth): its infosets, their slots, and where each infoset's slots start
        self.layers = [[], []]
        for p in (0, 1):
            mine = self.player == p
            for d in range(int(depth[mine].max()) + 1 if mine.any() else 0):
                I = np.flatnonzero(mine & (depth == d))
                slots, which = expand(self.off[I], self.nact[I])
                starts = np.concatenate([[0], np.cumsum(self.nact[I])[:-1]])
                self.layers[p].append((I, slots, starts, which))
        # each sequence's child infosets
        order = np.argsort(self.parent, kind="stable")
        self.child_inf = order
        cnt = np.bincount(self.parent, minlength=ns + 2)
        self.child_n = cnt
        self.child_start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        shape = (ns + 2, ns + 2)
        A = sp.csr_matrix((a["pay"], (a["s1"], a["s2"])), shape=shape)
        C = sp.csr_matrix((a["mass"], (a["s1"], a["s2"])), shape=shape)
        # pay[p]: rows p's sequences, columns the opponent's, p's own payoff; mass[p]: chance's weight
        self.pay = [A, (-A.T).tocsr()]
        self.mass = [C, C.T.tocsr()]

    def save(self, path):
        np.savez(path, **self.arrays)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    # ------------------------------------------------------------ passes

    def uniform(self):
        return 1.0 / self.nact[self.seq_inf[:-2]]

    def normalise(self, x):
        tot = np.add.reduceat(x, self.off[:-1])[self.seq_inf[:-2]]
        return np.where(tot > 0, x / np.where(tot > 0, tot, 1.0), self.uniform())

    def plan(self, sigma):
        """Each sequence's own reach (both players in one vector)"""
        x = np.empty(self.ns + 2)
        x[self.ns:] = 1.0
        for p in (0, 1):
            for I, slots, starts, which in self.layers[p]:
                x[slots] = x[self.parent[I]][which] * sigma[slots]
        return x

    def best_response(self, p, x):
        """p's best response to the opponent's part of plan x. Returns its value (p's payoff), every sequence's value
        with the best play after it (`u`), and every infoset's (`v`); all are weighted by the opponent's and chance's reach"""
        u = self.pay[p] @ np.where(self.seq_player == p, 0.0, x)
        v = np.zeros(self.NI)
        for I, slots, starts, which in reversed(self.layers[p]):
            m = np.maximum.reduceat(u[slots], starts)
            v[I] = m
            u += np.bincount(self.parent[I], m, minlength=self.ns + 2)
        return u[self.ns + p], u, v

    def br_strategy(self, p, u, sigma, last=False):
        """sigma with p's rows replaced by the pure best response read off u (the first action at ties; `last`: the last)"""
        out = sigma.copy()
        for I, slots, starts, which in self.layers[p]:
            m = np.maximum.reduceat(u[slots], starts)
            best = np.flatnonzero(u[slots] >= m[which])
            if last:
                best = best[::-1]
            _, k = np.unique(which[best], return_index=True)
            out[slots] = 0.0
            out[slots[best[k]]] = 1.0
        return out

    def exploit(self, i, sigma):
        """The opponent's best-response value against player i's strategy: i's half of NashConv"""
        return self.best_response(1 - i, self.plan(sigma))[0]

    def nash_conv(self, sigma, parts=False):
        x = self.plan(sigma)
        a, b = self.best_response(1, x)[0], self.best_response(0, x)[0]
        return (a, b) if parts else a + b  # parts: (what P1's strategy gives away, what P2's does), each including the game value

    def value(self, sigma):
        """P1's payoff when both play sigma"""
        x = self.plan(sigma)
        return float(np.where(self.seq_player == 0, x, 0.0) @ (self.pay[0] @ np.where(self.seq_player == 1, x, 0.0)))

    def action_values(self, p, x_other, sigma):
        """p's value of each of its sequences when p plays sigma after it and the opponent plan x_other (`q`), and each
        infoset's (`v`): both weighted by the opponent's and chance's reach. Divide by cf_reach for a value per visit"""
        q = self.pay[p] @ np.where(self.seq_player == p, 0.0, x_other)
        v = np.zeros(self.NI)
        for I, slots, starts, which in reversed(self.layers[p]):
            m = np.add.reduceat(q[slots] * sigma[slots], starts)
            v[I] = m
            q += np.bincount(self.parent[I], m, minlength=self.ns + 2)
        return q, v

    def cf_reach(self, p, x):
        """Each of p's infosets' probability of being reached when p tries to: chance and the opponent's plan x"""
        w = self.mass[p] @ np.where(self.seq_player == p, 0.0, x)
        out = np.zeros(self.NI)
        for I, slots, starts, which in reversed(self.layers[p]):
            r = w[slots[starts]]  # every action passes on the infoset's whole reach
            out[I] = r
            w += np.bincount(self.parent[I], r, minlength=self.ns + 2)
        return out

    def own_reach(self, x):
        return x[self.parent]

    def reaches(self, sigma, last=False):
        """(self-play reach, reach against the opponent's best response, own reach), per infoset"""
        x = self.plan(sigma)
        own = self.own_reach(x)
        self_play, vs_br = np.zeros(self.NI), np.zeros(self.NI)
        for i in (0, 1):
            m = self.player == i
            self_play[m] = (own * self.cf_reach(i, x))[m]
            _, u, _ = self.best_response(1 - i, x)
            y = self.plan(self.br_strategy(1 - i, u, sigma, last))
            vs_br[m] = (own * self.cf_reach(i, y))[m]
        return self_play, vs_br, own

    # ------------------------------------------------------------ swaps

    def swapped(self, sigma, ref, mask):
        return np.where(mask[self.seq_inf[:-2]], ref, sigma)

    def group(self, sigma, ref, mask):
        """NashConv(sigma) - NashConv(sigma with every infoset of the mask from ref)"""
        return self.nash_conv(sigma) - self.nash_conv(self.swapped(sigma, ref, mask))

    def bounds(self, sigma, ref, last=False):
        """Per infoset, the fall of NashConv when its row is swapped and the opponent keeps its best response to sigma"""
        x = self.plan(sigma)
        out = np.zeros(self.NI)
        for i in (0, 1):
            _, u, _ = self.best_response(1 - i, x)
            y = self.plan(self.br_strategy(1 - i, u, sigma, last))
            q, _ = self.action_values(i, y, sigma)  # i's own payoffs: the opponent loses what i gains
            for I, slots, starts, which in self.layers[i]:
                out[I] = x[self.parent[I]] * np.add.reduceat((ref[slots] - sigma[slots]) * q[slots], starts)
        return out

    def single_swaps(self, sigma, ref, infosets=None, chunk=3_000_000):
        """Per infoset, the exact fall of NashConv when its row alone is swapped (nan where not asked for)"""
        want = np.zeros(self.NI, dtype=bool)
        want[np.arange(self.NI) if infosets is None else infosets] = True
        fault = np.where(want, 0.0, np.nan)
        x = self.plan(sigma)
        diff = ref - sigma
        moved = np.maximum.reduceat(np.abs(diff), self.off[:-1]) > 0
        maxa = int(self.nact.max())
        for i in (0, 1):
            o = 1 - i
            _, u0, v0 = self.best_response(o, x)
            P = self.pay[i]
            I = np.flatnonzero(want & moved & (self.player == i) & (x[self.parent] > 0))
            if not len(I):
                continue
            # (swap, own sequence, change of its plan): the infoset's own slots, then everything after them
            s, k = expand(self.off[I], self.nact[I])
            dx = x[self.parent[I]][k] * diff[s]
            ks, ss, ds = [], [], []
            while len(s):
                keep = dx != 0
                k, s, dx = k[keep], s[keep], dx[keep]
                ks.append(k), ss.append(s), ds.append(dx)
                c, a = expand(self.child_start[s], self.child_n[s])
                J = self.child_inf[c]
                s2, b = expand(self.off[J], self.nact[J])
                k, dx, s = k[a][b], dx[a][b] * sigma[s2], s2
            k, s, dx = np.concatenate(ks), np.concatenate(ss), np.concatenate(ds)
            order = np.argsort(k, kind="stable")
            k, s, dx = k[order], s[order], dx[order]
            rows = np.diff(P.indptr)[s].astype(np.int64)
            # cut between swaps, about `chunk` matrix entries each
            per = np.bincount(k, rows, minlength=len(I))
            part = (np.cumsum(per) - 1) // chunk
            cuts = np.searchsorted(k, np.concatenate([[0], np.flatnonzero(np.diff(part)) + 1, [len(I)]]))
            total = np.zeros(len(I))
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                if lo == hi:
                    continue
                e, j = expand(P.indptr[s[lo:hi]], rows[lo:hi])
                self._carry(o, k[lo:hi][j], P.indices[e].astype(np.int64), -dx[lo:hi][j] * P.data[e], u0, v0, maxa, total)
            fault[I] = -total
        return fault

    def _carry(self, o, k, s, du, u0, v0, maxa, total):
        """Changes du of the responder o's sequence values, per swap k, carried up to its empty sequence (into total)"""
        base = self.ns + 2
        waiting = {}
        sd = self.seq_depth[s]
        for d in np.unique(sd):
            m = sd == d
            waiting.setdefault(int(d), []).append((k[m], s[m], du[m]))
        for d in range(max(waiting), -1, -1):
            if d not in waiting:
                continue
            k, s, du = (np.concatenate([w[j] for w in waiting[d]]) for j in range(3))
            keys = k * base + s
            order = np.argsort(keys, kind="stable")
            keys = keys[order]
            st = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1]]))
            du = np.add.reduceat(du[order], st)
            k, s = keys[st] // base, keys[st] % base
            J = self.seq_inf[s]
            pst = np.flatnonzero(np.concatenate([[True], (k[1:] != k[:-1]) | (J[1:] != J[:-1])]))
            pk, pJ = k[pst], J[pst]
            which = np.repeat(np.arange(len(pst)), np.diff(np.concatenate([pst, [len(k)]])))
            M = np.full((len(pst), maxa), -np.inf)
            all_s, w2 = expand(self.off[pJ], self.nact[pJ])
            M[w2, all_s - self.off[pJ][w2]] = u0[all_s]
            M[which, s - self.off[J]] += du
            dv = M.max(axis=1) - v0[pJ]
            keep = dv != 0
            up, pk, dv = self.parent[pJ[keep]], pk[keep], dv[keep]
            ud = self.seq_depth[up]
            for dd in np.unique(ud):
                m = ud == dd
                waiting.setdefault(int(dd), []).append((pk[m], up[m], dv[m]))
        for k, s, du in waiting.get(-1, []):
            np.add.at(total, k, du)

    def table(self, sigma, ref, exact="all", real_only=True, seed=0):
        """The per-infoset table as a dict of columns (see the module's text)"""
        bound = self.bounds(sigma, ref)
        self_play, vs_br, own = self.reaches(sigma)
        rows = np.flatnonzero(self.real) if real_only else np.arange(self.NI)
        if exact == "all":
            pick = rows
        elif exact == "none":
            pick = rows[:0]
        else:
            how, K = exact.split(":")
            if how == "top":
                pick = rows[np.argsort(-bound[rows], kind="stable")[:int(K)]]
            else:
                pick = np.random.default_rng(seed).choice(rows, min(int(K), len(rows)), replace=False)
        fault = self.single_swaps(sigma, ref, pick) if len(pick) else np.full(self.NI, np.nan)
        return {"infoset": rows, "player": self.player[rows] + 1, "own_depth": self.depth[rows], "actions": self.nact[rows],
                "reach_self": self_play[rows], "reach_br": vs_br[rows], "own_reach": own[rows], "bound": bound[rows], "fault": fault[rows]}


def read_strategy(arg, S):
    if arg == "uniform":
        return S.uniform()
    x = np.load(arg) if str(arg).endswith(".npy") else np.fromfile(arg, dtype="<f8")
    assert len(x) == S.ns, f"{arg}: {len(x)} entries, the tree has {S.ns} action slots"
    return S.normalise(x)


# ---------------------------------------------------------------- against brute force


SELFTEST = ["kuhn", "leduc", "signal:seed=30", "goofspiel:4", "liars-dice:3", "duel:seed=1"]


def selftest(games):
    """Every single swap, bound, group swap and reach against experiments/t08_noise.py's tree and best response (separate
    code: node arrays, no sequence form), one full best response per swap"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("t08_experiment", ROOT / "experiments" / "t08_noise.py")
    t08 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t08)
    rng = np.random.default_rng(7)
    ok = True
    for game in games:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.bin"
            r = subprocess.run([LAB, "export", game, str(path)], capture_output=True, text=True)
            if r.returncode:
                print(f"{game}: not exported ({r.stderr.strip()[:200]})")
                ok = False
                continue
            S = SeqForm.from_tree(path)
            T = t08.Tree(t08.equilibria.load(path))
        nc = lambda s: T.best_response(0, s) + T.best_response(1, s)  # noqa: E731
        worst = dict(nash_conv=0.0, fault=0.0, group=0.0, reach=0.0, bound_below_fault=0.0)
        swaps = 0
        for trial in range(3):
            # a sparse strategy with zeros, a blurred one, and near-solved ones: CFR's average against its last iterate
            if trial == 0:
                sigma = S.normalise(rng.exponential(size=S.ns) ** 4 * (rng.random(S.ns) < 0.7))
                ref = S.normalise(rng.exponential(size=S.ns) * (rng.random(S.ns) < 0.5))
            else:
                ref, last = T.cfr(100 if trial == 1 else 400)
                sigma = last if trial == 2 else S.normalise(ref + 0.1 * S.uniform())
            worst["nash_conv"] = max(worst["nash_conv"], abs(S.nash_conv(sigma) - nc(sigma)))
            fault, bound = S.single_swaps(sigma, ref), S.bounds(sigma, ref)
            base = nc(sigma)
            real = np.flatnonzero(S.real)
            for I in real if len(real) <= 400 else rng.choice(real, 400, replace=False):
                b = sigma.copy()
                sl = slice(S.off[I], S.off[I + 1])
                b[sl] = ref[sl]
                worst["fault"] = max(worst["fault"], abs(base - nc(b) - fault[I]))
                swaps += 1
            worst["bound_below_fault"] = max(worst["bound_below_fault"], (fault - bound).max())
            mask = rng.random(S.NI) < 0.4
            worst["group"] = max(worst["group"], abs(S.group(sigma, ref, mask) - (base - nc(S.swapped(sigma, ref, mask)))))
            # reaches from the node arrays: self-play, and with the tree's own best response of the opponent
            self_play, vs_br, _ = S.reaches(sigma)
            at = np.flatnonzero(T.dec)
            r = np.bincount(T.infoset[at], T.down(T.pe(sigma))[at], minlength=S.NI)
            worst["reach"] = max(worst["reach"], np.abs(r - self_play).max())
            for i in (0, 1):
                x = S.plan(sigma)
                _, u, _ = S.best_response(1 - i, x)
                r = np.bincount(T.infoset[at], T.down(T.pe(S.br_strategy(1 - i, u, sigma)))[at], minlength=S.NI)
                worst["reach"] = max(worst["reach"], np.abs((r - vs_br)[S.player == i]).max())
        good = all(v < 1e-10 * max(S.range, 1.0) for v in worst.values())
        ok &= good
        print(f"{game}: {S.NI} infosets, {swaps} swaps by brute force, range {S.range:g}; largest differences "
              + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + (": ok" if good else ": FAILED"))
    print("selftest:", "ok" if ok else "FAILED")
    return ok


def main():
    if sys.argv[1:2] == ["selftest"]:
        sys.exit(0 if selftest(sys.argv[2:] or SELFTEST) else 1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("sigma")
    ap.add_argument("ref")
    ap.add_argument("--out", default="swap_test.csv")
    ap.add_argument("--exact", default="all")
    ap.add_argument("--group", action="append", default=[])
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--lab")
    a = ap.parse_args()
    import pandas as pd
    S = SeqForm.from_tree(a.game) if Path(a.game).is_file() else SeqForm.from_game(a.game, a.lab)
    sigma, ref = read_strategy(a.sigma, S), read_strategy(a.ref, S)
    print(f"{a.game}: {S.arrays['sizes'][0]} nodes, {S.NI} infosets ({S.real.sum()} with a choice), {len(S.arrays['pay'])} sequence pairs, payoff range {S.range:g}")
    nc = S.nash_conv(sigma)
    print(f"NashConv (payoff units): sigma {nc:.6e}, ref {S.nash_conv(ref):.6e}")
    for i in (0, 1):
        m = S.player == i
        print(f"  all of P{i + 1} from ref: NashConv falls by {S.group(sigma, ref, m):.6e}")
    d = pd.DataFrame(S.table(sigma, ref, a.exact, a.real))
    d.to_csv(a.out, index=False, float_format="%.9g")
    f = d.fault.dropna()
    print(f"{len(f)} exact swaps: faults sum to {f.sum():.6e} (positive ones {f[f > 0].sum():.6e}); bounds sum to {d.bound.sum():.6e} -> {a.out}")
    for g in a.group:
        mask = np.zeros(S.NI, dtype=bool)
        mask[np.loadtxt(g, dtype=int, ndmin=1)] = True
        print(f"group {g}: {mask.sum()} infosets, NashConv falls by {S.group(sigma, ref, mask):.6e}")


if __name__ == "__main__":
    lower_priority()
    main()
