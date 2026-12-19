"""Topic 08: chance, luck and sampling noise computed exactly from the tree

    python experiments/t08_noise.py measure [JOBS]   the measures on every game (default 6 processes)
    python experiments/t08_noise.py probes           the `lab probe` runs this topic adds
    python experiments/t08_noise.py check            self-checks on a few small games

Games: E4's corpus (276, results/e4-corpus.csv) and E6's ladder (results/e8-probe.csv), each
exported with `lab export` (the target-alt2 build) and held as arrays in Python.

Profiles: uniform; plain CFR's average after 100 iterations (alternating, uniform weights:
the lab's `cfr`, as in experiments/t01_profiles.py, implemented here on the tree so it scales
to the ladder's 300,000-node games; checked against `lab features`' cfr_nc_100); CFR's
current iterate after 100 iterations; and for the 136 LP games the LP's vertex (star).

Sampling noise. `lab probe` (src/lab/runner.rs `probe`) holds a strategy, runs M traversals,
and sums over every infoset and action of both players the variance of one traversal's
sampled regret (per traversal of the infoset's player); the signal is the sum of the exact
counterfactual regrets' squares, r(I, a) = sum_h pi_-i(h) (v_i(h, a) - v_i(h)). Under outcome
sampling (src/lab/solver.rs `outcome` and `walk`) chance and the opponent are sampled on
their own strategies and only the traverser explores, with s(a) = eps/|A| + (1 - eps) sigma(a).
For traverser i, with pi_o the reach by chance and the opponent and Q the traverser's
sampling probability of its own actions so far:

- no baseline: the sampled regret of (I, k) on terminal z through h in I, action a, is
  (1[a = k] - sigma_k) u_i(z) T / Q(z) with T the traverser's sigma-product below h's action.
  Its second moment is sum_h sum_a (1[a = k] - sigma_k)^2 pi_o(h) W(ha) / (Q(h) s(a)), where
  W(n) = E[Y_n^2] for the importance-sampled value Y_n: W = u^2 at a terminal, sum p W(child)
  at chance and opponent nodes, sum (sigma^2 / s) W(child) at the traverser's;
- perfect ("oracle") baseline, b(h, a) = v(ha): every estimated value is exact, so the only
  noise is which history of I the traversal reaches: the second moment is
  sum_h pi_o(h) (v_i(hk) - v_i(h))^2 / Q(h). The lab's predictive baseline, with the strategy
  held, becomes this baseline on every edge whose subtree it has visited since.

The variance (second moment minus r^2) is split exactly, by the law of total variance along
the path (a martingale over the nodes), into each node's between-children variance, labelled
by the node's kind (chance, opponent, the traverser's own exploration) and by its place
relative to the infoset (above it: which history is reached; at it: the traverser's sampled
action; below it: the sampled value). The oracle baseline's variance is exactly the "above"
part. Also: external sampling's variance without a baseline (chance and opponent sampled, own
actions enumerated) and both schemes' expected nodes per traversal.

Luck (measure 1): on-policy, Var(u) = sum_n pi(n) B(n) with B(n) the between-children variance
of P1's value at n; the chance share is the chance nodes' part. P1's and P2's mixing shares
are the rest. The mixing-too variant (Dreef et al. 2004: the opponent's draws count as luck)
for player i is chance + the opponent's mixing.

Rare large payoffs (measure 3): max over traversers and terminals of pi_i(z) |u(z)| / Q_i(z)
over the payoff range (the terminal's reach under sigma over its sampling probability, times
the payoff), and variants.

A model of the lab's predictive baseline (var_model): each edge's baseline is exact with
probability x_e (sampled at least once in the traversals so far, times the reach-weighted
chance its child's edges are exact), zero otherwise, independently; the variance follows in
closed form and is averaged over the probe's window (warm 0 at uniform play, warm 10,000 at
the CFR profiles). It ignores that warm-up baselines were learned under other strategies.

Writes results/t08-games.csv (game x profile) and results/t08-probe.csv (the probes run here).
The whole `measure` run takes about a minute of CPU on 7 processes at below-normal priority.
"""

import ctypes
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import equilibria  # noqa: E402

LAB = str(ROOT / "target-alt2" / "release" / "lab")
equilibria.LAB = LAB
RESULTS = ROOT / "results"
EPS = 0.6
KINDS = ("chance", "opp", "own")


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


# ---------------------------------------------------------------- the tree


class Tree:
    """An exported tree as flat arrays: nodes, edges, and action slots per infoset"""

    def __init__(self, raw):
        nodes, children, chance, player = raw
        self.kind = np.array([x[0] for x in nodes], dtype=np.int64)
        self.first = np.array([x[1] for x in nodes], dtype=np.int64)
        self.nedges = np.array([x[2] for x in nodes], dtype=np.int64)
        self.infoset = np.array([x[3] for x in nodes], dtype=np.int64)
        self.value = np.array([x[4] for x in nodes], dtype=float)
        n = self.n = len(nodes)
        self.echild = np.array(children, dtype=np.int64)
        self.cprob = np.array(chance, dtype=float)
        self.player = np.array(player, dtype=np.int64)
        E = len(self.echild)
        self.eparent = np.repeat(np.arange(n), self.nedges)
        self.eact = np.arange(E) - self.first[self.eparent]
        pk = self.kind[self.eparent]
        self.eplayer = np.where(pk >= 2, pk - 2, -1)
        self.dec = self.kind >= 2
        NI = self.NI = len(self.player)
        nact = np.zeros(NI, dtype=np.int64)
        nact[self.infoset[self.dec]] = self.nedges[self.dec]
        self.nact = nact
        self.off = np.concatenate([[0], np.cumsum(nact)[:-1]])
        self.NS = int(nact.sum())
        self.slot = np.full(E, -1, dtype=np.int64)
        de = self.eplayer >= 0
        self.slot[de] = self.off[self.infoset[self.eparent[de]]] + self.eact[de]
        self.slot_inf = np.repeat(np.arange(NI), nact)
        self.slot_player = self.player[self.slot_inf]
        self.parent = np.full(n, -1, dtype=np.int64)
        self.parent[self.echild] = self.eparent
        self.in_edge = np.full(n, -1, dtype=np.int64)
        self.in_edge[self.echild] = np.arange(E)
        assert (self.echild > self.eparent).all(), "children must come after their parents"
        depth = np.zeros(n, dtype=np.int64)
        for e in range(E):  # in order: a parent's depth is final before its edges
            depth[self.echild[e]] = depth[self.eparent[e]] + 1
        self.depth = depth
        ed = depth[self.eparent]
        order = np.argsort(ed, kind="stable")
        bounds = np.searchsorted(ed[order], np.arange(ed.max() + 2)) if E else [0]
        self.levels = [order[bounds[d]:bounds[d + 1]] for d in range(len(bounds) - 1)]
        rep = np.full(NI, -1, dtype=np.int64)
        dn = np.nonzero(self.dec)[0]
        rep[self.infoset[dn[::-1]]] = dn[::-1]  # the first history of each infoset
        self.rep = rep
        self.leaf = np.where(self.kind == 0, self.value, 0.0)
        term = self.value[self.kind == 0]
        self.range = float(term.max() - term.min())

    # passes ---------------------------------------------------------

    def pe(self, sigma):
        p = self.cprob.copy()
        de = self.eplayer >= 0
        p[de] = sigma[self.slot[de]]
        return p

    def up(self, w, src):
        """x[n] = src[n] + sum over n's edges of w_e x[child]; bottom-up"""
        x = src.astype(float).copy()
        for lv in reversed(self.levels):
            x += np.bincount(self.eparent[lv], w[lv] * x[self.echild[lv]], minlength=self.n)
        return x

    def down(self, f):
        """r[root] = 1, r[child] = r[parent] f_e; top-down"""
        r = np.zeros(self.n)
        r[0] = 1.0
        for lv in self.levels:
            r[self.echild[lv]] = r[self.eparent[lv]] * f[lv]
        return r

    def down_add(self, f):
        r = np.zeros(self.n)
        for lv in self.levels:
            r[self.echild[lv]] = r[self.eparent[lv]] + f[lv]
        return r

    # strategies -----------------------------------------------------

    def uniform(self):
        return 1.0 / self.nact[self.slot_inf]

    def normalise(self, x):
        """Per infoset: x over its sum, or uniform where the sum is not positive"""
        tot = np.bincount(self.slot_inf, x, minlength=self.NI)[self.slot_inf]
        return np.where(tot > 0, x / np.where(tot > 0, tot, 1.0), 1.0 / self.nact[self.slot_inf])

    def regrets(self, p, sigma, pe=None, v=None):
        """Exact counterfactual regrets of p's slots at sigma (zeros elsewhere)"""
        pe = self.pe(sigma) if pe is None else pe
        v = self.up(pe, self.leaf) if v is None else v
        others = self.down(np.where(self.eplayer == p, 1.0, pe))
        eh = np.nonzero(self.eplayer == p)[0]
        sign = 1.0 if p == 0 else -1.0
        par = self.eparent[eh]
        contrib = others[par] * sign * (v[self.echild[eh]] - v[par])
        return np.bincount(self.slot[eh], contrib, minlength=self.NS)

    def cfr(self, T):
        """Plain CFR (alternating, uniform weights): the average and the current iterate after T"""
        R = np.zeros(self.NS)
        S = np.zeros(self.NS)
        sig = self.uniform()
        for _ in range(T):
            for p in (0, 1):
                pm = self.slot_player == p
                pe = self.pe(sig)
                own = self.down(np.where(self.eplayer == p, pe, 1.0))
                S[pm] += own[self.rep[self.slot_inf[pm]]] * sig[pm]
                r = self.regrets(p, sig, pe)
                R[pm] += r[pm]
                sig = np.where(pm, self.normalise(np.maximum(R, 0.0)), sig)
        return self.normalise(S), sig

    def best_response(self, p, sigma):
        """p's best-response value (in p's terms) against sigma's other player"""
        sign = 1.0 if p == 0 else -1.0
        mine = self.eplayer == p
        pe = self.pe(sigma)
        others = self.down(np.where(mine, 1.0, pe))
        odn = self.down_add(mine.astype(float))
        od = odn[self.rep]  # own depth of each infoset (-1 rep for none)
        br = sigma.copy()
        eh = np.nonzero(mine)[0]
        eh_od = od[self.infoset[self.eparent[eh]]]
        for d in range(int(eh_od.max()) if len(eh) else -1, -1, -1):
            v = self.up(self.pe(br), self.leaf)
            sel = eh[eh_od == d]
            q = np.bincount(self.slot[sel], others[self.eparent[sel]] * sign * v[self.echild[sel]], minlength=self.NS)
            slots = np.unique(self.slot[sel])
            inf = self.slot_inf[slots]
            imax = np.full(self.NI, -np.inf)
            np.maximum.at(imax, inf, q[slots])
            best = slots[q[slots] >= imax[inf]]
            _, firsts = np.unique(self.slot_inf[best], return_index=True)
            br[slots] = 0.0
            br[best[firsts]] = 1.0
        v = self.up(self.pe(br), self.leaf)
        return sign * v[0]

    def nash_conv(self, sigma):
        return (self.best_response(0, sigma) + self.best_response(1, sigma)) / self.range


# ---------------------------------------------------------------- measures


def luck(tree, sigma):
    """On-policy variance of P1's payoff split by the kind of node it is decided at"""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    reach = tree.down(pe)
    B = np.bincount(tree.eparent, pe * v[tree.echild] ** 2, minlength=tree.n) - v ** 2
    B = np.where(tree.kind == 0, 0.0, np.maximum(B, 0.0))
    part = reach * B
    C = part[tree.kind == 1].sum()
    M1 = part[tree.kind == 2].sum()
    M2 = part[tree.kind == 3].sum()
    tot = C + M1 + M2
    var_u = (reach[tree.kind == 0] * tree.value[tree.kind == 0] ** 2).sum() - v[0] ** 2
    out = {"value": v[0], "payoff_var": var_u / tree.range ** 2, "luck_check": abs(tot - var_u) / max(var_u, 1e-300)}
    if tot > 0:
        out.update({"luck_chance": C / tot, "mix_p1": M1 / tot, "mix_p2": M2 / tot,
                    "luck_mix_p1": (C + M2) / tot, "luck_mix_p2": (C + M1) / tot})
    else:
        out.update({"luck_chance": np.nan, "mix_p1": np.nan, "mix_p2": np.nan, "luck_mix_p1": np.nan, "luck_mix_p2": np.nan})
    return out


def noise(tree, sigma, eps=EPS, decompose=True, coverage=()):
    """Outcome sampling's (no baseline, oracle baseline, modelled predictive baseline) and
    external sampling's exact per-traversal regret variance at sigma, summed over every slot
    of both players; the signal; the decomposition; the rare-payoff measures.

    `coverage` lists traversal counts N: for each, the variance under a model of the lab's
    predictive baseline after N traversals at sigma (each edge's baseline exact with
    probability x_e, zero otherwise, independently; x_e is the chance the edge was sampled at
    least once in N traversals, times the reach-weighted chance its child's edges are exact)."""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    out = {k: 0.0 for k in ["signal", "var_os", "var_oracle", "var_es", "os_at"]
           + [f"os_{pos}_{k}" for pos in ("above", "below") for k in KINDS]}
    out.update({"nodes_os": 0.0, "nodes_es": 0.0, "rare_lit": 0.0, "rare_max": 0.0, "rare_conc": 0.0})
    for N in coverage:
        out[f"var_cov{N}"] = 0.0
    term = tree.kind == 0
    s_slot = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    per = []
    for i in (0, 1):
        mine = tree.eplayer == i
        s_e = np.where(mine, s_slot[np.maximum(tree.slot, 0)], 1.0)
        per.append((mine, s_e, tree.down(np.where(mine, s_e, pe))))  # sampled reach of each node
    if coverage:
        sampled_edge = [np.log1p(-np.minimum(r[tree.eparent] * np.where(m, s, pe), 1 - 1e-16)) for m, s, r in per]
    for i in (0, 1):
        sign = 1.0 if i == 0 else -1.0
        vi = sign * v
        mine, s_e, _ = per[i]
        pm = tree.slot_player == i
        po = tree.down(np.where(mine, 1.0, pe))
        Q = tree.down(np.where(mine, s_e, 1.0))
        eh = np.nonzero(mine)[0]
        par, ch, sl = tree.eparent[eh], tree.echild[eh], tree.slot[eh]
        sk = sigma[sl]
        inf_e = tree.infoset[par]
        na = tree.nact[inf_e]
        cc = (1 - sk) ** 2 + (na - 1) * sk ** 2  # sum over k of (1[a = k] - sigma_a)^2
        r_e = vi[ch] - vi[par]
        r = np.bincount(sl, po[par] * r_e, minlength=tree.NS)
        r2 = (r[pm] ** 2).sum()
        out["signal"] += r2
        # oracle baseline: only which history is reached
        m2o = np.bincount(sl, po[par] * r_e ** 2 / Q[par], minlength=tree.NS)
        above_total = m2o[pm].sum() - r2
        out["var_oracle"] += above_total
        # no baseline: slot k at h gets (1[a = k] - sigma_a) Y_ha / (Q(h) s_a) for the sampled a
        wgt = np.where(mine, pe ** 2 / s_e, pe)
        W = tree.up(wgt, tree.leaf ** 2)
        Te = po[par] * W[ch] / (Q[par] * s_e[eh])
        S2 = np.bincount(par, sk ** 2 * Te, minlength=tree.n)[par]
        m2 = np.bincount(sl, (1 - sk) ** 2 * Te + S2 - sk ** 2 * Te, minlength=tree.NS)
        out["var_os"] += m2[pm].sum() - r2
        # the modelled predictive baseline
        mu = pe  # sigma at decisions, chance's probabilities at chance nodes
        for N in coverage:
            logmiss = (N / 2) * (sampled_edge[0] + sampled_edge[1])
            c = -np.expm1(logmiss)  # sampled at least once in N traversals (N/2 per player)
            xbar = tree.up(pe * c, term.astype(float))
            x = c * xbar[tree.echild]
            ve = vi[tree.echild]
            EB = (np.bincount(tree.eparent, wgt * (1 - x) * ve ** 2, minlength=tree.n)
                  - np.bincount(tree.eparent, mu ** 2 * x * (1 - x) * ve ** 2, minlength=tree.n)
                  - np.bincount(tree.eparent, mu * (1 - x) * ve, minlength=tree.n) ** 2)
            EB = np.where(term, 0.0, EB)
            Vx = tree.up(wgt, EB)
            xa = x[eh]
            m = (1 - xa) * vi[ch]
            mbar = np.bincount(par, sk * m, minlength=tree.n)[par]
            at = (cc * (1 - xa) * vi[ch] ** 2 / s_e[eh] - cc * xa * (1 - xa) * vi[ch] ** 2 - (m - mbar) ** 2)
            below = cc / s_e[eh] * Vx[ch]
            out[f"var_cov{N}"] += (po[par] / Q[par] * (at + below)).sum() + above_total
        # external sampling, no baseline: own actions enumerated, independent subtrees
        Ves = tree.up(np.where(mine, pe ** 2, pe),
                      np.where(term | (tree.kind == 2 + i), 0.0,
                               np.bincount(tree.eparent, pe * vi[tree.echild] ** 2, minlength=tree.n) - vi ** 2))
        m2es = np.bincount(sl, po[par] * r_e ** 2, minlength=tree.NS)
        out["var_es"] += (po[par] * cc * Ves[ch]).sum() + m2es[pm].sum() - r2
        # nodes per traversal
        n_os = tree.up(np.where(mine, s_e, pe), np.ones(tree.n))
        n_es = tree.up(np.where(mine, 1.0, pe), np.ones(tree.n))
        out["nodes_os"] += n_os[0] / 2
        out["nodes_es"] += n_es[0] / 2
        # rare large payoffs
        own_reach = tree.down(np.where(mine, pe, 1.0))
        u = np.abs(tree.value[term]) / tree.range
        out["rare_lit"] = max(out["rare_lit"], float((own_reach[term] * u / Q[term]).max()))
        out["rare_max"] = max(out["rare_max"], float((u / Q[term]).max()))
        contrib = po[term] * u ** 2 / Q[term]
        if contrib.sum() > 0:
            out["rare_conc"] = max(out["rare_conc"], float(contrib.max() / contrib.sum()))
        if not decompose:
            continue
        # ---- the decomposition of the no-baseline variance
        nk = np.where(tree.kind == 1, 0, np.where(tree.kind == 2 + i, 2, np.where(tree.kind >= 2, 1, -1)))
        B = np.bincount(tree.eparent, wgt * vi[tree.echild] ** 2, minlength=tree.n) - vi ** 2
        B = np.where(term, 0.0, B)
        for k, name in enumerate(KINDS):
            Vk = tree.up(wgt, np.where(nk == k, B, 0.0))
            out[f"os_below_{name}"] += (cc * po[par] / (Q[par] * s_e[eh]) * Vk[ch]).sum()
        out["os_at"] += (po[par] / Q[par] * (cc * vi[ch] ** 2 / s_e[eh] - r_e ** 2)).sum()
        # above: G(n) = sum over (I, k) of (sum_{h in I under n} pi_o(n -> h) r_hk)^2
        hs = np.nonzero(tree.kind == 2 + i)[0]
        if len(hs) == 0:
            continue
        hpos = np.full(tree.n, -1, dtype=np.int64)
        hpos[hs] = np.arange(len(hs))
        maxa = int(tree.nedges[hs].max())
        Rm = np.zeros((len(hs), maxa))
        Rm[hpos[par], tree.eact[eh]] = r_e
        fin = np.ones(tree.n)
        fin[tree.echild] = np.where(mine, 1.0, pe)
        cur, hid, w = hs.copy(), np.arange(len(hs)), np.ones(len(hs))
        rn, rh, rw = [], [], []
        while len(cur):
            keep = w != 0
            rn.append(cur[keep])
            rh.append(hid[keep])
            rw.append(w[keep])
            w = w * fin[cur]
            cur = tree.parent[cur]
            ok = cur >= 0
            cur, hid, w = cur[ok], hid[ok], w[ok]
        rn, rh, rw = np.concatenate(rn), np.concatenate(rh), np.concatenate(rw)
        key = rn * tree.NI + tree.infoset[hs[rh]]
        uniq, ginv = np.unique(key, return_inverse=True)
        M = coo_matrix((rw, (ginv, rh)), shape=(len(uniq), len(hs))).tocsr()
        Rg = M @ Rm
        G = np.bincount(uniq // tree.NI, (Rg ** 2).sum(axis=1), minlength=tree.n)
        strict = G.copy()
        strict[hs] -= (Rm ** 2).sum(axis=1)
        wc = np.where(mine, 1.0 / s_e, pe)
        inc = np.bincount(tree.eparent, wc * G[tree.echild], minlength=tree.n) - strict
        inc = np.where(term, 0.0, po / Q * inc)
        for k, name in enumerate(KINDS):
            out[f"os_above_{name}"] += inc[nk == k].sum()
    return out


def profiles(tree, star=None):
    sig_avg, sig_cur = tree.cfr(100)
    out = {"uniform": tree.uniform(), "cfr100": sig_avg, "cfr100_cur": sig_cur}
    if star is not None:
        out["star"] = star
    return out


def star_profile(tree, raw, name):
    """The sequence-form LP's vertex as a slot vector (experiments/t01_profiles.py's star)"""
    import importlib.util
    import prototype
    spec = importlib.util.spec_from_file_location("t01_experiment", ROOT / "experiments" / "t01_profiles.py")
    t01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t01)
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    plans = []
    for p in (0, 1):
        _, x = game.sf.solve(p)
        plans.append(t01.clean(game.tp[p], np.maximum(x, 0.0), 1e-12))
    sigma = t01.to_sigma(game, plans)
    out = tree.uniform()
    for inf, s in sigma.items():
        out[tree.off[inf]:tree.off[inf] + tree.nact[inf]] = s
    return out


def export(name, tmp):
    path = Path(tmp) / "tree.bin"
    subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True)
    return equilibria.load(path)


# the probe's traversal counts: the baseline learns over the probe's 10,000 samples, after
# `warm` traversals (E8: 10,000); the probe pools all samples, so the model's variance is
# averaged over the window (trapezoid rule in traversals)
WINDOW0 = [0, 10, 30, 100, 300, 1000, 2000, 3000, 5000, 7500, 10_000]
WINDOW10K = [10_000, 12_500, 15_000, 17_500, 20_000]


def window_mean(o, grid):
    y = np.array([o.pop(f"var_cov{N}") for N in grid])
    x = np.array(grid, dtype=float)
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum() / (x[-1] - x[0]))


def measure(args):
    name, lp = args
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        raw = export(name, tmp)
    tree = Tree(raw)
    star = star_profile(tree, raw, name) if lp else None
    rows = []
    for prof, sig in profiles(tree, star).items():
        row = {"game": name, "profile": prof, "nodes": tree.n, "infosets": tree.NI, "range": tree.range,
               "nash_conv": tree.nash_conv(sig)}
        row.update(luck(tree, sig))
        grid = WINDOW0 if prof == "uniform" else WINDOW10K if prof.startswith("cfr") else []
        o = noise(tree, sig, coverage=grid)
        o["var_model"] = window_mean(o, grid) if grid else np.nan
        row.update(o)
        rows.append(row)
    for r in rows:
        r["seconds"] = time.time() - t0
    return rows


def games():
    corpus = pd.read_csv(RESULTS / "e4-corpus.csv").game.tolist()
    ladder = pd.read_csv(RESULTS / "e8-probe.csv").game.tolist()
    lp = set(pd.read_csv(RESULTS / "sharpness.csv").game)
    names = corpus + [g for g in ladder if g not in corpus]
    return [(g, g in lp) for g in names]


def main_measure(jobs):
    todo = games()
    # biggest first, so the pool doesn't wait on one at the end
    size = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game").nodes.to_dict()
    todo.sort(key=lambda x: -size.get(x[0], 300_000))
    print(f"{len(todo)} games", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        out = []
        for k, rows in enumerate(pool.imap_unordered(measure, todo, chunksize=1)):
            out.extend(rows)
            if k % 20 == 0:
                print(f"  {k + 1} of {len(todo)} ({rows[0]['game']}, {rows[0]['seconds']:.0f}s)", flush=True)
    pd.DataFrame(out).sort_values(["game", "profile"]).to_csv(RESULTS / "t08-games.csv", index=False)
    print("wrote results/t08-games.csv")


# ---------------------------------------------------------------- probes


def lab_probe(names, est, warm, samples, seed, out):
    """`lab probe` at below-normal priority, appending to out"""
    cmd = [LAB, "probe", "--games", ",".join(names), "--algos", "cfr", "--est", est, "--warm", str(warm),
           "--samples", str(samples), "--seeds", str(seed), "--jobs", "4", "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, creationflags=0x00004000 if os.name == "nt" else 0)


def main_probes():
    """os:0.6 without a baseline at uniform play (warm 0), to check the exact formula against
    the lab's own sampling on the whole corpus; the ladder's os:0.6/predict at warm 0, which
    Phase 6 has for the corpus only; E8's probe (os:0.6/predict, warm 10,000) on seed 2, and
    on seeds 3-8 for the ladder; and os:0.6/predict at uniform play with 1,000,000 samples on
    the check games"""
    out = RESULTS / "t08-probe.csv"
    names = [g for g, _ in games()]
    corpus = set(pd.read_csv(RESULTS / "e4-corpus.csv").game)
    done = set(pd.read_csv(out).game) if out.exists() else set()
    for start in range(0, len(names), 40):
        todo = [g for g in names[start:start + 40] if g not in done]
        if todo:
            lab_probe(todo, "os:0.6", 0, 100_000, 1, out)
        print(f"  os:0.6 warm 0: {min(start + 40, len(names))} of {len(names)}", flush=True)
    ladder = [g for g in names if g not in corpus]
    if not done:
        lab_probe(ladder, "os:0.6/predict", 0, 10_000, 1, out)
    # E8's probe again on a second seed: how well the probe agrees with itself
    have = pd.read_csv(out)
    if not ((have.estimator == "os:0.6/predict") & (have.warm == 10_000) & (have.seed == 2)).any():
        for start in range(0, len(names), 40):
            lab_probe(names[start:start + 40], "os:0.6/predict", 10_000, 10_000, 2, out)
    # and on seeds 3-8 for E6's ladder (seed 1 is E8's), where the dice's ratios disagree between seeds
    ladder_all = pd.read_csv(RESULTS / "e8-probe.csv").game.tolist()
    if not ((have.estimator == "os:0.6/predict") & (have.seed == 8)).any():
        lab_probe(ladder_all, "os:0.6/predict", 10_000, 10_000, "3-8", out)
    # the predictive baseline with the strategy held, given time: does it reach the oracle baseline?
    if not (have.samples == 1_000_000).any():
        lab_probe(CHECK_GAMES, "os:0.6/predict", 0, 1_000_000, 1, out)
    print("wrote results/t08-probe.csv")


# ---------------------------------------------------------------- checks


def simulate(tree, sigma, i, samples, seed=0, eps=EPS):
    """Monte Carlo of the lab's outcome-sampling regrets (no baseline) for traverser i:
    per slot, the mean and variance of one traversal's addition"""
    rng = np.random.default_rng(seed)
    pe = tree.pe(sigma)
    s_slot = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    total, squares = np.zeros(tree.NS), np.zeros(tree.NS)
    for _ in range(samples):
        n, path, q = 0, [], 1.0
        while tree.kind[n] != 0:
            f, k = tree.first[n], tree.nedges[n]
            if tree.kind[n] == 2 + i:
                inf = tree.infoset[n]
                sl = tree.off[inf] + np.arange(k)
                a = rng.choice(k, p=s_slot[sl] / s_slot[sl].sum())
                path.append((sl, a))
                n = tree.echild[f + a]
            else:
                a = rng.choice(k, p=pe[f:f + k] / pe[f:f + k].sum())
                n = tree.echild[f + a]
        u = tree.value[n] * (1.0 if i == 0 else -1.0)
        # walk back: tail ratio (sigma / s) below each own decision, Q above
        x = np.zeros(tree.NS)
        tail = 1.0
        qs = [s_slot[sl[a]] for sl, a in path]
        for j in range(len(path) - 1, -1, -1):
            sl, a = path[j]
            qa = qs[j]
            above = np.prod(qs[:j]) if j else 1.0
            value_a = u * tail / qa
            sig_a = sigma[sl[a]]
            add = -sig_a * value_a * np.ones(len(sl))
            add[a] = value_a * (1 - sig_a)
            x[sl] += add / above
            tail *= sig_a / qa
        total += x
        squares += x * x
    mean = total / samples
    return mean, squares / samples - mean ** 2


CHECK_GAMES = ["kuhn", "leduc", "duel:seed=11", "liars-dice:sides=3:dice=1-1:wild=1", "goofspiel:3:order=random:info=bids:payoff=points"]


def check():
    feats = pd.read_csv(RESULTS / "features.csv").set_index("game")
    for name in CHECK_GAMES:
        with tempfile.TemporaryDirectory() as tmp:
            raw = export(name, tmp)
        tree = Tree(raw)
        avg, cur = tree.cfr(100)
        nc = tree.nash_conv(avg)
        ref = feats.cfr_nc_100.get(name, np.nan)
        print(f"{name}: nodes {tree.n}, cfr100 NashConv {nc:.6e} (lab features {ref:.6e}), uniform {tree.nash_conv(tree.uniform()):.6f}"
              f" (lab {feats.uniform_nash_conv.get(name, np.nan):.6f})")
        for prof, sig in [("uniform", tree.uniform()), ("cfr100", avg), ("cfr100_cur", cur)]:
            o = noise(tree, sig, coverage=(0, 10 ** 12))
            above = sum(o[f"os_above_{k}"] for k in KINDS)
            below = sum(o[f"os_below_{k}"] for k in KINDS)
            print(f"   {prof}: signal {o['signal']:.4e} var_os {o['var_os']:.4e} (above+at+below {above + o['os_at'] + below:.4e}, "
                  f"cov0 {o['var_cov0']:.4e}) oracle {o['var_oracle']:.4e} (above {above:.4e}, cov inf {o['var_cov1000000000000']:.4e}) "
                  f"es {o['var_es']:.4e} nodes os {o['nodes_os']:.2f} es {o['nodes_es']:.1f}")
            lk = luck(tree, sig)
            print(f"   luck {lk['luck_chance']:.3f} mix {lk['mix_p1']:.3f} {lk['mix_p2']:.3f} check {lk['luck_check']:.1e}")
        if tree.n < 2000:
            o = noise(tree, cur, decompose=False)
            var = 0.0
            for i in (0, 1):
                _, vs = simulate(tree, cur, i, 200_000 if tree.n < 100 else 50_000, seed=i)
                var += vs[tree.slot_player == i].sum()
            print(f"   Monte Carlo at cfr100_cur: variance {var:.4e} against exact {o['var_os']:.4e}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "measure"
    if what == "measure":
        main_measure(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what == "probes":
        main_probes()
    elif what == "check":
        check()
