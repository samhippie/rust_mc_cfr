"""Topic 03: near-ties and how long until the support settles

    python experiments/t03_neartie.py check GAME            the fast engine against t01's pdcfr_last
    python experiments/t03_neartie.py runs [JOBS]           pdcfr+ and plain CFR on the stalled games
    python experiments/t03_neartie.py dose [JOBS]           P3: the margin-perturbation dose-response
    python experiments/t03_neartie.py cycles [JOBS]         P4 and the cycle gain: windows along the run
    python experiments/t03_neartie.py peel [JOBS]           widen the last action to change, repeatedly

A vectorised sequence-form CFR (`Engine`) that follows `lab run`'s `pdcfr+` step by step
(t01's `pdcfr_last`, which matches the lab: the discount is applied at the start of each
iteration, before the prediction is added) and plain CFR (alternating, regret matching
without a floor). Each iteration it compares the support of the last iterate (the strategy
the next iteration plays: behaviour probability above PLAYED) with the previous one and
keeps, per sequence, the last iteration its status changed and how often it changed.

Definitions (fixed before looking at the results):

- support: the actions with behaviour probability above PLAYED = 1e-9 (a second threshold,
  1e-6, is kept as a check), at infosets the run's final iterate reaches by its own play
  (realisation probability of the parent sequence above 1e-9).
- T_conv: the first checkpoint (16 a decade) where the last iterate's NashConv is at most
  1e-13 of the payoff range. A converged run goes on to max(1.5 T_conv, T_conv + 2000) so
  the support it ends on has settled.
- T_settle: the last iteration at which any tracked action changed support status. The
  action(s) that changed then are the "last to change"; each ends played (it joined) or
  unplayed (it left).
- the run's converged point z: the final last iterate of a converged run; for a run that
  did not converge, the L1-nearest equilibrium to its final iterate (one LP per player).
- at z, per action at infosets z reaches by its own play: the gap (best counterfactual value
  minus the action's, with a best response below unplayed actions, over the payoff range)
  and the sequence probability. delta_a = smallest gap of an unplayed action above TIE =
  1e-11, delta_b = smallest sequence probability of a played action, delta = min of the two;
  R = ||z0 - z|| + ||z|| (L2 over both players' realisation plans, z0 uniform).
- plateau start t0: the earliest checkpoint from which the last iterate's NashConv stays
  within 10 times its median over the checkpoints in [T_settle / 2, T_settle] until
  T_settle. Plateau length L = T_settle - t0.

Writes results/t03-*.csv. Per-run arrays (checkpoints) go to F:/claude-hdd-scratch/rust_mc_cfr-lab/t03/.
"""

import ctypes
import os
import pickle
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import equilibria  # noqa: E402
import prototype  # noqa: E402

LAB = str(ROOT / "target-alt2" / "release" / "lab")
equilibria.LAB = LAB
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t03")
PLAYED = (1e-9, 1e-6)
REACHED = 1e-9
TIE = 1e-11
FLOOR = 1e-13
ALPHA = 2.3
HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


# ---------------------------------------------------------------- games


def export(name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True)
        return equilibria.load(path)


def build(name, raw):
    """A prototype.Game from a raw tree (possibly perturbed)"""
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    values = [n[4] for n in raw[0] if n[0] == 0]
    game.range = max(values) - min(values)
    game._solution = None
    game.raw = raw
    return game


def perturb(raw, infoset, action, delta):
    """The tree with `delta` added to P1's payoff at every terminal below `action` at every
    history of `infoset`"""
    nodes, children, chance, player = raw
    nodes = list(nodes)
    stack = [children[n[1] + action] for n in nodes if n[0] >= 2 and n[3] == infoset]
    hit = 0
    while stack:
        i = stack.pop()
        kind, first, edges, inf, value = nodes[i]
        if kind == 0:
            nodes[i] = (kind, first, edges, inf, value + delta)
            hit += 1
        else:
            stack.extend(children[first:first + edges])
    assert hit > 0
    return nodes, children, chance, player


# ---------------------------------------------------------------- the engine


class Plex:
    """One player's sequences renumbered so that each infoset's sequences are contiguous and
    infosets come in order of depth"""

    def __init__(self, tp):
        depth = {}
        owner = {}
        for i, (parent, seqs) in enumerate(tp.infosets):
            for s in seqs:
                owner[int(s)] = i
        for i, (parent, seqs) in enumerate(tp.infosets):
            depth[i] = 0 if parent == 0 else depth[owner[int(parent)]] + 1  # parents come first in tp
        order = sorted(range(len(tp.infosets)), key=lambda i: (depth[i], i))
        self.order = order  # internal infoset k is tp.infosets[order[k]]
        perm = [0]
        for i in order:
            perm.extend(int(s) for s in tp.infosets[i][1])
        self.perm = np.array(perm)  # internal sequence j is original sequence perm[j]
        inv = np.empty(len(perm), dtype=np.int64)
        inv[self.perm] = np.arange(len(perm))
        self.inv = inv
        self.n = len(perm)
        m = len(order)
        self.lens = np.array([len(tp.infosets[i][1]) for i in order])
        self.starts = np.concatenate([[1], 1 + np.cumsum(self.lens)[:-1]])  # internal index of each infoset's first sequence
        self.parent = np.array([inv[int(tp.infosets[i][0])] for i in order])
        self.seq_inf = np.zeros(self.n, dtype=np.int64)
        for k in range(m):
            self.seq_inf[self.starts[k]:self.starts[k] + self.lens[k]] = k
        self.seq_parent = np.zeros(self.n, dtype=np.int64)
        self.seq_parent[1:] = self.parent[self.seq_inf[1:]]
        self.inv_len = np.zeros(self.n)
        self.inv_len[1:] = 1.0 / self.lens[self.seq_inf[1:]]
        d = np.array([depth[i] for i in order])
        self.levels = []  # (infoset slice, sequence slice, reduceat offsets within it, parents)
        for lv in range(int(d.max()) + 1 if m else 0):
            ks = np.nonzero(d == lv)[0]
            k0, k1 = int(ks[0]), int(ks[-1]) + 1
            s0, s1 = int(self.starts[k0]), int(self.starts[k1 - 1] + self.lens[k1 - 1])
            self.levels.append((k0, k1, s0, s1, self.starts[k0:k1] - s0, self.parent[k0:k1]))
        self.red = self.starts - 1  # offsets for reduceat over arrays[1:]

    def match(self, v):
        """Regret matching: the positive parts over their sum per infoset, uniform where none"""
        pos = np.maximum(v[1:], 0.0)
        tot = np.add.reduceat(pos, self.red)
        t = tot[self.seq_inf[1:]]
        out = np.zeros(self.n)
        out[1:] = np.where(t > 0, pos / np.where(t > 0, t, 1.0), self.inv_len[1:])
        return out

    def positive_sum(self, v):
        return np.add.reduceat(np.maximum(v[1:], 0.0), self.red)

    def plan(self, sigma):
        x = np.empty(self.n)
        x[0] = 1.0
        for k0, k1, s0, s1, off, par in self.levels:
            x[s0:s1] = x[self.seq_parent[s0:s1]] * sigma[s0:s1]
        return x

    def regrets(self, sigma, g):
        """Counterfactual regrets of every sequence's action, and the value"""
        u = g.copy()
        r = np.zeros(self.n)
        for k0, k1, s0, s1, off, par in reversed(self.levels):
            v = np.add.reduceat(sigma[s0:s1] * u[s0:s1], off)
            r[s0:s1] = u[s0:s1] - np.repeat(v, self.lens[k0:k1])
            u += np.bincount(par, weights=v, minlength=self.n)
        return r, u[0]

    def best(self, g):
        u = g.copy()
        for k0, k1, s0, s1, off, par in reversed(self.levels):
            v = np.maximum.reduceat(u[s0:s1], off)
            u += np.bincount(par, weights=v, minlength=self.n)
        return u[0]

    def values(self, sigma, g):
        """Each sequence's counterfactual value with `sigma` below, and each infoset's"""
        u = g.copy()
        vinf = np.zeros(len(self.lens))
        for k0, k1, s0, s1, off, par in reversed(self.levels):
            v = np.add.reduceat(sigma[s0:s1] * u[s0:s1], off)
            vinf[k0:k1] = v
            u += np.bincount(par, weights=v, minlength=self.n)
        return u, vinf


class Engine:
    """A game in internal numbering: payoff matrix and both players' treeplexes"""

    def __init__(self, game):
        self.game = game
        self.px = [Plex(game.tp[0]), Plex(game.tp[1])]
        A = game.sf.matrix(0).tocsr()
        A = A[self.px[0].perm][:, self.px[1].perm].tocsr()
        self.A, self.AT = A, A.T.tocsr()
        self.range = game.range

    def gradient(self, p, other):
        return self.A @ other if p == 0 else -(self.AT @ other)

    def nash_conv(self, plans):
        return self.px[0].best(self.gradient(0, plans[1])) + self.px[1].best(self.gradient(1, plans[0]))

    def to_original(self, p, x):
        out = np.empty_like(x)
        out[self.px[p].perm] = x
        return out

    def to_internal(self, p, x):
        return x[self.px[p].perm]

    def uniform(self, p):
        return self.px[p].plan(self.px[p].inv_len.copy())


def d(t):
    return t ** ALPHA / (t ** ALPHA + 1.0)


def marks(budget, per_decade=16):
    m = np.unique(np.round(np.logspace(0, np.log10(budget), int(per_decade * np.log10(budget)) + 1)).astype(int))
    return set(m.tolist())


class Run:
    """pdcfr+ (as `lab run`) or plain CFR, with per-iteration support tracking"""

    def __init__(self, eng, rule="pdcfr+"):
        self.eng, self.rule = eng, rule
        self.R = [np.zeros(px.n) for px in eng.px]
        self.m = [np.zeros(px.n) for px in eng.px]
        self.t = 0
        self.sigma = [px.match(np.zeros(px.n)) for px in eng.px]  # the last iterate (next iteration's play)
        self.last_flip = [[np.zeros(px.n, dtype=np.int64) for px in eng.px] for _ in PLAYED]
        self.flips = [[np.zeros(px.n, dtype=np.int64) for px in eng.px] for _ in PLAYED]
        self.support = [[s > tau for s in self.sigma] for tau in PLAYED]
        self.inst = [np.zeros(px.n) for px in eng.px]  # the last iteration's instantaneous regrets

    def step(self):
        eng, px = self.eng, self.eng.px
        self.t += 1
        t = self.t
        if self.rule == "pdcfr+":
            if t > 1:
                f = d(t - 1)
                self.R = [r * f for r in self.R]
            sig = [px[p].match(self.R[p] + self.m[p]) for p in (0, 1)]
            plans = [px[p].plan(sig[p]) for p in (0, 1)]
            for p in (0, 1):
                r, _ = px[p].regrets(sig[p], eng.gradient(p, plans[1 - p]))
                self.R[p] = np.maximum(self.R[p] + r, 0.0)
                self.m[p] = r
                self.inst[p] = r
                sig[p] = px[p].match(self.R[p] + self.m[p])
                plans[p] = px[p].plan(sig[p])
            f = d(t)
            self.sigma = [px[p].match(self.R[p] * f + self.m[p]) for p in (0, 1)]
        else:  # plain CFR: alternating, regret matching on the cumulative regrets
            sig = self.sigma
            plans = [px[p].plan(sig[p]) for p in (0, 1)]
            for p in (0, 1):
                r, _ = px[p].regrets(sig[p], eng.gradient(p, plans[1 - p]))
                self.R[p] = self.R[p] + r
                self.inst[p] = r
                sig[p] = px[p].match(self.R[p])
                plans[p] = px[p].plan(sig[p])
            self.sigma = sig
        for k, tau in enumerate(PLAYED):
            for p in (0, 1):
                now = self.sigma[p] > tau
                ch = np.flatnonzero(now != self.support[k][p])
                if len(ch):
                    self.last_flip[k][p][ch] = t
                    self.flips[k][p][ch] += 1
                    self.support[k][p] = now

    def plans(self):
        return [self.eng.px[p].plan(self.sigma[p]) for p in (0, 1)]

    def normaliser(self, p):
        """Per infoset, the sum the last iterate is normalised by"""
        if self.rule == "pdcfr+":
            return self.eng.px[p].positive_sum(self.R[p] * d(self.t) + self.m[p])
        return self.eng.px[p].positive_sum(self.R[p])


def run(eng, rule, budget, per_decade=16, keep=True, stop=True):
    """A run to convergence (and on to 1.5 times that) or the budget, with checkpoints"""
    r = Run(eng, rule)
    mk = marks(budget, per_decade)
    cps = []
    conv = None
    end = budget
    t0 = time.time()
    while r.t < end:
        r.step()
        if r.t in mk or r.t == end:
            x = r.plans()
            nc = eng.nash_conv(x) / eng.range
            cp = {"t": r.t, "nc": nc}
            if keep:
                cp["x"] = [a.copy() for a in x]
                cp["sigma"] = [a.copy() for a in r.sigma]
                cp["S"] = [r.normaliser(p) for p in (0, 1)]
                cp["R"] = [a.copy() for a in r.R]
                cp["inst"] = [a.copy() for a in r.inst]
                cps.append(cp)
            else:
                cps.append(cp)
            if stop and conv is None and nc <= FLOOR:
                conv = r.t
                end = min(budget, max(int(1.5 * conv), conv + 2000))
                mk.add(end)
    return r, cps, conv, time.time() - t0


# ---------------------------------------------------------------- the converged point


def nearest_equilibrium(game, p, plan, slack=1e-11):
    """The L1-nearest equilibrium plan of player p (original numbering) to `plan`"""
    sf = game.sf
    value, _ = sf.solve(p)
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = sf.lp(p)
    nq = A_ub.shape[1] - nx
    eye = identity(nx, format="csr")
    rows = vstack([hstack([A_ub, csr_matrix((A_ub.shape[0], nx))]),
                   hstack([csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1)), csr_matrix((1, nx))]),
                   hstack([eye, csr_matrix((nx, nq)), -eye]),
                   hstack([-eye, csr_matrix((nx, nq)), -eye])]).tocsr()
    b = np.concatenate([b_ub, [-(value - slack * game.range)], plan, -plan])
    eq = hstack([A_eq, csr_matrix((A_eq.shape[0], nx))]).tocsr()
    c = np.concatenate([np.zeros(nx + nq), np.ones(nx)])
    r = linprog(c, A_ub=rows, b_ub=b, A_eq=eq, b_eq=b_eq, bounds=bounds + [(0, None)] * nx, method="highs", options=HIGHS)
    assert r.status == 0, r.message
    return np.maximum(r.x[:nx], 0.0), r.fun


def clean_plan(px, x, cut=1e-12):
    """Behaviour from a plan (internal numbering), entries at or below cut of the parent
    dropped, uniform where unreached; returns (sigma, plan)"""
    sigma = np.zeros(px.n)
    xp = x[px.seq_parent]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(xp > 1e-300, x / np.where(xp > 1e-300, xp, 1.0), 0.0)
    b[0] = 0.0
    b = np.where(b > cut, b, 0.0)
    tot = np.add.reduceat(b[1:], px.red)
    t = tot[px.seq_inf[1:]]
    sigma[1:] = np.where(t > 0, b[1:] / np.where(t > 0, t, 1.0), px.inv_len[1:])
    return sigma, px.plan(sigma)


def point_measures(eng, z, played=PLAYED[0]):
    """Per sequence (internal numbering), at the profile z (plans): whether its infoset is
    reached by its own player's play, behaviour probability, sequence probability, the
    counterfactual gap over the range (best response below unplayed actions), the infoset's
    opponent-and-chance reach. Returns a dict of per-player arrays."""
    out = []
    for p in (0, 1):
        px = eng.px[p]
        own = z[p]
        sigma, _ = clean_plan(px, own, 0.0)
        g = eng.gradient(p, z[1 - p])
        # completed: best response below unreached own infosets, bottom up
        u = g.copy()
        reached_inf = own[px.parent] > REACHED
        sig = sigma.copy()
        for k0, k1, s0, s1, off, par in reversed(px.levels):
            q = u[s0:s1]
            mx = np.maximum.reduceat(q, off)
            v = np.add.reduceat(sig[s0:s1] * q, off)
            unr = ~reached_inf[k0:k1]
            v = np.where(unr, mx, v)
            u += np.bincount(par, weights=v, minlength=px.n)
        best = np.maximum.reduceat(u[1:], px.red)
        gap = np.zeros(px.n)
        gap[1:] = (best[px.seq_inf[1:]] - u[1:]) / eng.range
        # opponent and chance reach of each infoset: the plan of the other player times chance
        # equals the counterfactual weight; get it as the sum of |A| weights is not exact, so
        # use the value of a unit payoff: reach W_I = sum_h pi_-p(h). Computed in the caller
        # from the tree when needed.
        beh = np.zeros(px.n)
        beh[1:] = sigma[1:]
        out.append({"reached": np.concatenate([[False], reached_inf[px.seq_inf[1:]]]), "behaviour": beh,
                    "prob": own.copy(), "gap": gap, "played": np.concatenate([[True], beh[1:] > played])})
    return out


def delta_measures(eng, z):
    pm = point_measures(eng, z)
    da, db, wa, wb = np.inf, np.inf, None, None
    ties = 0
    for p in (0, 1):
        m = pm[p]
        sel = m["reached"].copy()
        sel[0] = False
        un = sel & ~m["played"]
        pl = sel & m["played"]
        g = m["gap"]
        ties += int((un & (g <= TIE)).sum())
        cand = np.flatnonzero(un & (g > TIE))
        if len(cand):
            j = cand[np.argmin(g[cand])]
            if g[j] < da:
                da, wa = g[j], (p, int(j))
        cand = np.flatnonzero(pl)
        if len(cand):
            j = cand[np.argmin(m["prob"][cand])]
            if m["prob"][j] < db:
                db, wb = m["prob"][j], (p, int(j))
    z0 = [eng.uniform(0), eng.uniform(1)]
    R = np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(z0, z))) + np.sqrt(sum((b ** 2).sum() for b in z))
    return {"delta_a": da, "delta_b": db, "delta": min(da, db), "which_a": wa, "which_b": wb, "ties": ties, "R": R}, pm


def cf_reach(eng, p, z_other):
    """Per infoset of player p (internal), the opponent-and-chance reach sum_h pi_-p(h):
    the counterfactual value of every action when every terminal pays 1 to p"""
    game = eng.game
    raw = game.raw
    nodes, children, chance, player = raw
    # reach by the opponent's behaviour and chance, from the tree
    px_o = eng.px[1 - p]
    sig_o, _ = clean_plan(px_o, z_other, 0.0)
    sig_orig = eng.to_original(1 - p, sig_o)
    tp_o = game.tp[1 - p]
    sf = game.sf
    beh = {}
    for inf in sf.parent[1 - p]:
        k = sf.actions[inf]
        beh[inf] = np.array([sig_orig[sf.seqs[1 - p][(inf, a)]] for a in range(k)])
    W = {}
    stack = [(0, 1.0)]
    while stack:
        i, w = stack.pop()
        kind, first, edges, inf, value = nodes[i]
        if kind == 0 or w == 0.0:
            continue
        if kind == 2 + p:
            W[inf] = W.get(inf, 0.0) + w
            for e in range(first, first + edges):
                stack.append((children[e], w))
        elif kind == 1:
            for e in range(first, first + edges):
                stack.append((children[e], w * chance[e]))
        else:
            b = beh[inf]
            for a, e in enumerate(range(first, first + edges)):
                stack.append((children[e], w * b[a]))
    return W


def converged_point(eng, r, conv):
    """z: the final last iterate if the run converged, else the L1-nearest equilibrium"""
    x = r.plans()
    if conv is not None:
        return x, 0.0
    z = []
    moved = 0.0
    for p in (0, 1):
        orig = eng.to_original(p, x[p])
        zp, dist = nearest_equilibrium(eng.game, p, orig)
        z.append(eng.to_internal(p, zp))
        moved += dist
    return z, moved


# ---------------------------------------------------------------- one game


def tracked(eng, z):
    """Per player, the sequences at infosets z reaches by its own play"""
    out = []
    for p in (0, 1):
        px = eng.px[p]
        m = np.zeros(px.n, bool)
        m[1:] = z[p][px.seq_parent[1:]] > REACHED
        out.append(m)
    return out


def settle_stats(r, tr, k=0):
    """T_settle and the sequences that changed last, over the tracked sequences"""
    best, who = 0, []
    for p in (0, 1):
        lf = np.where(tr[p], r.last_flip[k][p], 0)
        mx = int(lf.max())
        if mx > best:
            best, who = mx, [(p, int(j)) for j in np.flatnonzero(lf == mx)]
        elif mx == best and mx > 0:
            who += [(p, int(j)) for j in np.flatnonzero(lf == mx)]
    return best, who


def side_settle(r, tr, pm, k=0):
    """The last change among actions that end unplayed with a strict gap (they left), and
    among actions that end played (they joined)"""
    un, pl = 0, 0
    for p in (0, 1):
        m = pm[p]
        lf = r.last_flip[k][p]
        a = tr[p] & ~m["played"] & (m["gap"] > TIE)
        b = tr[p] & m["played"]
        a[0] = b[0] = False
        if a.any():
            un = max(un, int(lf[a].max()))
        if b.any():
            pl = max(pl, int(lf[b].max()))
    return un, pl


def plateau(cps, ts):
    """t0 and the plateau level: see the module docstring"""
    t = np.array([c["t"] for c in cps])
    nc = np.array([c["nc"] for c in cps])
    if ts <= 1:
        return 1, np.nan
    win = (t >= ts / 2) & (t <= ts)
    if not win.any():
        win = t <= ts
    level = float(np.median(nc[win]))
    before = np.flatnonzero((t <= ts) & (nc > 10 * level))
    if len(before) == 0:
        return int(t[0]), level
    after = before[-1] + 1
    return int(t[after]) if after < len(t) else ts, level


def analyse(name, eng, rule, r, cps, conv, secs, z=None, extra=None):
    """The run's row (settle times, the last action to change, delta at z) and per-action
    rows. z defaults to the run's own converged point (plain CFR is given pdcfr+'s)."""
    moved = np.nan
    if z is None:
        z, moved = converged_point(eng, r, conv)
    dm, pm = delta_measures(eng, z)
    tr = tracked(eng, z)
    W = [cf_reach(eng, p, z[1 - p]) for p in (0, 1)]
    ids = [lambda p, j: int(eng.game.tp[p].ids[eng.px[p].order[eng.px[p].seq_inf[j]]])][0]
    row = {"game": name, "rule": rule, "sequences": max(eng.px[0].n, eng.px[1].n), "iterations": r.t,
           "converged": conv, "final_nc": cps[-1]["nc"], "projection_l1": moved, "seconds": secs}
    row.update({k: v for k, v in dm.items() if not k.startswith("which")})
    ts_all = {}
    for k, tau in enumerate(PLAYED):
        ts, who = settle_stats(r, tr, k)
        un, pl = side_settle(r, tr, pm, k)
        tag = "" if k == 0 else "_1e6"
        row[f"t_settle{tag}"] = ts
        row[f"t_unplayed{tag}"] = un
        row[f"t_played{tag}"] = pl
        ts_all[k] = (ts, who)
    ts, who = ts_all[0]
    t0, level = plateau(cps, ts)
    row["t0"], row["plateau_level"] = t0, level
    c0 = min(cps, key=lambda c: abs(np.log(c["t"]) - np.log(max(t0, 1))))
    cs = min(cps, key=lambda c: abs(np.log(c["t"]) - np.log(max(ts, 1))))
    row["n_last"] = len(who)
    # the last to change: the one with the smallest margin of its kind (gap if it ends
    # unplayed, sequence probability if it ends played)
    info = []
    for p, j in who:
        m = pm[p]
        ended = "played" if m["played"][j] else "unplayed"
        info.append((p, j, ended, m["gap"][j], m["prob"][j], m["behaviour"][j]))
    un_ = [x for x in info if x[2] == "unplayed"]
    pl_ = [x for x in info if x[2] == "played"]
    row["last_kind"] = "+".join(sorted({x[2] for x in info})) if info else "none"
    if info:
        pick = min(un_, key=lambda x: x[3]) if un_ else min(pl_, key=lambda x: x[4])
        p, j, ended, gap, prob, beh = pick
        px = eng.px[p]
        k_inf = px.seq_inf[j]
        row.update({"last_player": p, "last_seq": int(px.perm[j]), "last_infoset": ids(p, j),
                    "last_action": int(j - px.starts[k_inf]), "last_ended": ended, "last_gap": gap,
                    "last_prob": prob, "last_behaviour": beh, "last_flips": int(r.flips[0][p][j]),
                    "last_margin": gap if ended == "unplayed" else prob,
                    "last_tie": bool(ended == "unplayed" and gap <= TIE)})
        row["S_t0"] = float(c0["S"][p][k_inf]) / eng.range if "S" in c0 else np.nan
        row["S_ts"] = float(cs["S"][p][k_inf]) / eng.range if "S" in cs else np.nan
        row["reach_cf"] = W[p].get(ids(p, j), 0.0)
        row["own_reach"] = float(z[p][px.parent[k_inf]])
    for key in ("which_a", "which_b"):
        w = dm[key]
        if w is not None:
            p, j = w
            px = eng.px[p]
            row[f"{key}_infoset"] = ids(p, j)
            row[f"{key}_player"] = p
            row[f"{key}_action"] = int(j - px.starts[px.seq_inf[j]])
            row[f"{key}_last_flip"] = int(r.last_flip[0][p][j])
            row[f"{key}_flips"] = int(r.flips[0][p][j])
            row[f"{key}_reach_cf"] = W[p].get(ids(p, j), 0.0)
            row[f"{key}_S_t0"] = float(c0["S"][p][px.seq_inf[j]]) / eng.range if "S" in c0 else np.nan
            if key == "which_b":
                # P7: the smallest played sequence probability at t0 and at T_settle
                row["b_prob_t0"] = float(c0["x"][p][j]) if "x" in c0 else np.nan
                row["b_prob_ts"] = float(cs["x"][p][j]) if "x" in cs else np.nan
    if extra:
        row.update(extra)
    actions = []
    for p in (0, 1):
        px, m = eng.px[p], pm[p]
        for j in np.flatnonzero(tr[p]):
            actions.append({"game": name, "rule": rule, "player": p, "seq": int(px.perm[j]), "infoset": ids(p, j),
                            "action": int(j - px.starts[px.seq_inf[j]]), "played": bool(m["played"][j]),
                            "gap": m["gap"][j], "prob": m["prob"][j], "behaviour": m["behaviour"][j],
                            "reach_cf": W[p].get(ids(p, j), 0.0), "own_reach": float(z[p][px.seq_parent[j]]),
                            "last_flip": int(r.last_flip[0][p][j]), "flips": int(r.flips[0][p][j]),
                            "last_flip_1e6": int(r.last_flip[1][p][j]), **(extra or {})})
    return row, z, pm, actions


def save_cps(tag, cps):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with open(SCRATCH / f"{tag}.pkl", "wb") as f:
        pickle.dump(cps, f)


def safe(name):
    return name.replace(":", "_").replace("+", "_").replace("=", "-")


def save_part(kind, tag, rows, actions, trace):
    d = SCRATCH / "parts" / kind
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{tag}.pkl", "wb") as f:
        pickle.dump((rows, actions, trace), f)


def collect(kind):
    d = SCRATCH / "parts" / kind
    rows, actions, traces = [], [], []
    for f in sorted(d.glob("*.pkl")):
        a, b, c = pickle.load(open(f, "rb"))
        rows += a
        actions += b
        traces += c
    for suffix, data in (("", rows), ("-actions", actions), ("-traces", traces)):
        if data:
            pd.DataFrame(data).to_csv(RESULTS / f"t03-{kind}{suffix}.csv", index=False)
    print(f"t03-{kind}: {len(rows)} runs, {len(actions)} action rows")


def one(args):
    """pdcfr+ on a game, then plain CFR scored at pdcfr+'s converged point"""
    name, budget, cfr_budget = args
    tag = f"{safe(name)}__{budget}"
    if (SCRATCH / "parts" / "runs" / f"{tag}.pkl").exists():
        return name
    t0 = time.time()
    raw = export(name)
    game = build(name, raw)
    eng = Engine(game)
    rows, actions, trace = [], [], []
    r, cps, conv, secs = run(eng, "pdcfr+", budget)
    row, z, pm, acts = analyse(name, eng, "pdcfr+", r, cps, conv, secs)
    rows.append(row)
    actions += acts
    trace += [{"game": name, "rule": "pdcfr+", "t": c["t"], "nc": c["nc"]} for c in cps]
    save_cps(f"{tag}__pdcfr+", [{k: v for k, v in c.items() if k in ("t", "nc", "x", "sigma", "S")} for c in cps])
    print(f"{name} pdcfr+: conv {conv} settle {row.get('t_settle')} last {row.get('last_ended')} margin "
          f"{row.get('last_margin', np.nan):.1e} delta_a {row['delta_a']:.1e} delta_b {row['delta_b']:.1e} [{time.time() - t0:.0f}s]", flush=True)
    if cfr_budget:
        r, cps, conv, secs = run(eng, "cfr", cfr_budget, keep=False, stop=False)
        row, _, _, acts = analyse(name, eng, "cfr", r, cps, conv, secs, z=z)
        rows.append(row)
        actions += acts
        trace += [{"game": name, "rule": "cfr", "t": c["t"], "nc": c["nc"]} for c in cps]
        print(f"{name} cfr: unplayed side settled at {row['t_unplayed']} [{time.time() - t0:.0f}s]", flush=True)
    for x in rows:
        x["budget"] = budget
    save_part("runs", tag, rows, actions, trace)
    return name


# ---------------------------------------------------------------- sets


def stalled_lp(limit=2100):
    import e12_resist as er
    s = er.stalled()
    s["hard"] = (s["R/sparse"] > 1e-13) & (s["R"] > 1e-13)
    s = s[s.sequences <= limit].sort_values("sequences")
    return s


def check(name, iterations=300):
    """The engine against t01's pdcfr_last (which matches `lab run`)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("t01x", ROOT / "experiments" / "t01_profiles.py")
    t01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t01)
    raw = export(name)
    game = build(name, raw)
    eng = Engine(game)
    r = Run(eng, "pdcfr+")
    for _ in range(iterations):
        r.step()
    ref = t01.pdcfr_last(game, iterations)
    mine = [eng.to_original(p, x) for p, x in enumerate(r.plans())]
    diff = max(np.abs(a - b).max() for a, b in zip(ref, mine))
    print(f"{name}: max |plan difference| after {iterations} iterations {diff:.2e}; NashConv {game.nash_conv(mine) / game.range:.3e} "
          f"vs {game.nash_conv(ref) / game.range:.3e}")
    # plain CFR against t01's cfr_averages: compare the averages via our own average
    rc = Run(eng, "cfr")
    sums = [np.zeros(px.n) for px in eng.px]
    for _ in range(100):
        x = rc.plans()
        sums = [s + a for s, a in zip(sums, x)]
        rc.step()
    ref = t01.cfr_averages(game, {100})[100]
    mine = [eng.to_original(p, s / s[0]) for p, s in enumerate(sums)]
    print(f"plain CFR average after 100: max difference {max(np.abs(a - b).max() for a, b in zip(ref, mine)):.2e}")


def runs(jobs, budget=1_000_000, cfr_budget=1_000_000):
    s = stalled_lp()
    tasks = [(g, budget, cfr_budget) for g in sorted(s.index, key=lambda g: -s.loc[g, "sequences"])]
    print(f"{len(tasks)} games", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        for name in pool.imap_unordered(one, tasks):
            pass
    collect("runs")


# ---------------------------------------------------------------- P4 and the cycle model


CYCLING = ["leduc+skew:2:883+drop:0.25:838", "leduc:cap=1", "signal:seed=30", "signal:seed=34",
           "leduc+noise:0.1:953+skew:2:122", "signal:seed=9", "signal:seed=63", "signal:seed=5",
           "signal:seed=890+skew:1:891", "signal:seed=19"]  # E12: period two at 20,000 iterations
DRIFTING = ["duel:seed=53", "leduc:bets=2-2", "duel:seed=27", "duel:seed=51"]


def cycle_windows(args):
    """pdcfr+ with a window of `window` iterations at checkpoints from 1,000 (8 a decade) up
    to `budget` (or 1.2 times the first checkpoint at the floor). In each window: per action
    (at infosets the player's own current play reaches), how often its support status
    changed; for the action that changed most (the cycling action), its shares, its
    instantaneous counterfactual regrets and its infoset's normaliser S each iteration, from
    which k (the fall in the action's regret per unit of share, least squares) and g = k/S,
    E12's cycle gain (a cycle of period two needs g > 2/3 with the full prediction)."""
    name, budget, window = args
    tag = f"{safe(name)}__{budget}"
    if (SCRATCH / "parts" / "cycles" / f"{tag}.pkl").exists():
        return name
    raw = export(name)
    eng = Engine(build(name, raw))
    r = Run(eng, "pdcfr+")
    cps = sorted({int(round(10 ** (3 + k / 8))) for k in range(int(8 * (np.log10(budget) - 3)) + 1)})
    rows = []
    end = budget
    t0 = time.time()
    for T in cps:
        if T > end:
            break
        while r.t < T:
            r.step()
        before = [f.copy() for f in r.flips[0]]
        shares, inst, norm = [], [], []
        for _ in range(window):
            shares.append([x.copy() for x in r.sigma])
            norm.append([r.normaliser(p) for p in (0, 1)])
            r.step()
            inst.append([x.copy() for x in r.inst])
        nc = eng.nash_conv(r.plans()) / eng.range
        x = r.plans()
        found = []
        for p in (0, 1):
            px = eng.px[p]
            fl = r.flips[0][p] - before[p]
            reach = np.zeros(px.n, bool)
            reach[1:] = x[p][px.seq_parent[1:]] > 1e-6
            fl = np.where(reach, fl, 0)
            fl[0] = 0
            for j in np.flatnonzero(fl >= window // 2):
                found.append((int(fl[j]), p, int(j)))
        if not found:
            rows.append({"game": name, "T": T, "nc": nc, "flips": 0, "cyclers": 0, "seconds": time.time() - t0})
        for n_flip, p, j in sorted(found, reverse=True)[:20]:
            px = eng.px[p]
            k_inf = px.seq_inf[j]
            sv = np.array([sh[p][j] for sh in shares])
            rv = np.array([ins[p][j] for ins in inst])
            Sv = np.array([nm[p][k_inf] for nm in norm])
            k = -np.cov(rv, sv)[0, 1] / np.var(sv, ddof=1) if np.var(sv) > 0 else np.nan
            rows.append({"game": name, "T": T, "nc": nc, "flips": n_flip, "cyclers": len(found), "player": p,
                         "infoset": int(eng.game.tp[p].ids[px.order[k_inf]]), "action": int(j - px.starts[k_inf]),
                         "seq": int(px.perm[j]), "share_max": sv.max(), "share_min": sv.min(),
                         "seq_prob": float(x[p][j]), "k": k, "S": Sv.mean(),
                         "g": k / Sv.mean() if Sv.mean() > 0 else np.nan, "r_mean": rv.mean(), "seconds": time.time() - t0})
        if nc <= FLOOR and end == budget:
            end = int(1.2 * T)
    save_part("cycles", tag, rows, [], [])
    print(f"{name}: {len(rows)} windows, last T {rows[-1]['T']} nc {rows[-1]['nc']:.1e} [{time.time() - t0:.0f}s]", flush=True)
    return name


def cycles(jobs, budget=1_000_000, window=40):
    tasks = [(g, budget, window) for g in CYCLING + DRIFTING]
    with Pool(jobs, initializer=lower_priority) as pool:
        for _ in pool.imap_unordered(cycle_windows, tasks):
            pass
    collect("cycles")


# ---------------------------------------------------------------- P3 and P5: the dose-response


DOSE_GAMES = ["duel:seed=53", "leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=34", "signal:seed=5", "duel:seed=51"]
DOSE_LAST = ["signal:seed=34", "duel:seed=51"]  # hard games whose last change is an unplayed action (strict gap) other than delta_a's
FACTORS = [0.3, 1.0, 3.0, 10.0, 30.0]
SEEDED = {1.0: 3, 10.0: 3}           # pdcfr+ seeds (relative jitter 1e-7 * seed in the shift)
CFR_FACTORS = [1.0, 10.0, 100.0]


def baseline_point(name, budget=1_000_000):
    """The baseline run's converged point z (internal numbering) and its row"""
    tag = f"{safe(name)}__{budget}"
    rows, _, _ = pickle.load(open(SCRATCH / "parts" / "runs" / f"{tag}.pkl", "rb"))
    row = [x for x in rows if x["rule"] == "pdcfr+"][0]
    cps = pickle.load(open(SCRATCH / f"{tag}__pdcfr+.pkl", "rb"))
    return cps[-1]["x"], row


def dose_one(args):
    name, target, factor, seed, rule, budget = args
    tag = f"{safe(name)}__{target}__{factor:g}__{seed}__{rule}"
    if (SCRATCH / "parts" / "dose" / f"{tag}.pkl").exists():
        return tag
    t0 = time.time()
    raw = export(name)
    base = build(name, raw)
    beng = Engine(base)
    x_final, brow = baseline_point(name)
    # the baseline's converged point
    class _R:
        pass
    fake = _R()
    fake.plans = lambda: x_final
    z, _ = converged_point(beng, fake, brow["converged"] if not pd.isna(brow["converged"]) else None)
    dm, pm = delta_measures(beng, z)
    if target == "a":
        p, j = dm["which_a"]
    else:  # the last action to change, which must end unplayed with a strict gap
        p = int(brow["last_player"])
        j = int(beng.px[p].inv[int(brow["last_seq"])])
    px = beng.px[p]
    inf = int(base.tp[p].ids[px.order[px.seq_inf[j]]])
    action = int(j - px.starts[px.seq_inf[j]])
    m = pm[p]["gap"][j]
    assert not pm[p]["played"][j] and m > TIE, (name, target, m)
    W = cf_reach(beng, p, z[1 - p])[inf]
    shift = m * (1.0 - factor) * base.range / W * (1.0 + 1e-7 * seed)   # in p's utility
    graw = perturb(raw, inf, action, shift if p == 0 else -shift)
    game = build(name, graw)
    eng = Engine(game)
    # checks: z is still an equilibrium, the value is the same, and the action's gap is factor * m
    zc = z
    nc_z = eng.nash_conv(zc) / eng.range
    pm2 = point_measures(eng, zc)
    gap2 = pm2[p]["gap"][j] * eng.range / base.range
    v0 = base.sf.solve(0)[0]
    v1 = game.sf.solve(0)[0]
    others = []
    for q in (0, 1):
        sel = pm[q]["reached"] & ~pm[q]["played"] & (pm[q]["gap"] > TIE)
        sel[0] = False
        if q == p:
            sel[j] = False
        if sel.any():
            others.append(np.max(np.abs(pm2[q]["gap"][sel] * eng.range - pm[q]["gap"][sel] * base.range) / base.range))
    check = {"z_nc_perturbed": nc_z, "gap_before": m, "gap_after": gap2, "value_change": (v1 - v0) / base.range,
             "other_gaps_change": max(others) if others else 0.0, "shift": shift / base.range, "reach_cf": W}
    extra = {"target": target, "factor": factor, "seed": seed, "dose_player": p, "dose_infoset": inf, "dose_action": action}
    if rule == "pdcfr+":
        r, cps, conv, secs = run(eng, "pdcfr+", budget, keep=True)
        row, _, _, acts = analyse(name, eng, "pdcfr+", r, cps, conv, secs, extra={**extra, **check})
    else:
        r, cps, conv, secs = run(eng, "cfr", budget, keep=False, stop=False)
        row, _, _, acts = analyse(name, eng, "cfr", r, cps, conv, secs, z=zc, extra={**extra, **check})
    row["dose_last_flip"] = int(r.last_flip[0][p][j])
    row["dose_flips"] = int(r.flips[0][p][j])
    trace = [{"game": name, "rule": rule, "factor": factor, "seed": seed, "target": target, "t": c["t"], "nc": c["nc"]} for c in cps]
    acts = [a for a in acts if a["player"] == p and a["infoset"] == inf]
    save_part("dose", tag, [row], acts, trace)
    print(f"{tag}: conv {conv} settle {row['t_settle']} dose action last in support {row['dose_last_flip']} "
          f"(gap {m:.1e} -> {gap2:.1e}, z nc {nc_z:.1e}, value change {check['value_change']:.1e}) [{time.time() - t0:.0f}s]", flush=True)
    return tag


def dose(jobs, budget=1_000_000):
    tasks = []
    for g in DOSE_GAMES:
        for f in FACTORS:
            for seed in range(SEEDED.get(f, 1)):
                tasks.append((g, "a", f, seed, "pdcfr+", budget))
        for f in CFR_FACTORS:
            tasks.append((g, "a", f, 0, "cfr", budget))
    for g in DOSE_LAST:
        for f in FACTORS:
            for seed in range(SEEDED.get(f, 1)):
                tasks.append((g, "last", f, seed, "pdcfr+", budget))
    with Pool(jobs, initializer=lower_priority) as pool:
        for _ in pool.imap_unordered(dose_one, tasks):
            pass
    collect("dose")


def peel_one(args):
    """Widen, by `factor`, the margin of the last action to change; rerun; repeat while the
    last action to change is an unplayed action with a strict gap (at most `rounds` times).
    The perturbations accumulate; the baseline's converged point stays an equilibrium."""
    name, factor, rounds, budget = args
    tag = f"{safe(name)}__peel{factor:g}"
    if (SCRATCH / "parts" / "peel" / f"{tag}.pkl").exists():
        return tag
    raw = export(name)
    base = build(name, raw)
    beng = Engine(base)
    x_final, brow = baseline_point(name)

    class _R:
        pass
    fake = _R()
    fake.plans = lambda: x_final
    z, _ = converged_point(beng, fake, brow["converged"] if not pd.isna(brow["converged"]) else None)
    dm, pm = delta_measures(beng, z)
    W = [cf_reach(beng, q, z[1 - q]) for q in (0, 1)]
    targets, rows = [], []
    row = dict(brow)
    for k in range(rounds + 1):
        if k > 0:
            if not (row.get("last_ended") == "unplayed" and row.get("last_gap", 0) > TIE):
                break
            q = int(row["last_player"])
            j = int(beng.px[q].inv[int(row["last_seq"])])
            if (q, j) in targets:
                break
            targets.append((q, j))
            graw = raw
            for q2, j2 in targets:
                px = beng.px[q2]
                inf = int(base.tp[q2].ids[px.order[px.seq_inf[j2]]])
                a = int(j2 - px.starts[px.seq_inf[j2]])
                shift = pm[q2]["gap"][j2] * (1.0 - factor) * base.range / W[q2][inf]
                graw = perturb(graw, inf, a, shift if q2 == 0 else -shift)
            eng = Engine(build(name, graw))
            r, cps, conv, secs = run(eng, "pdcfr+", budget, keep=True)
            row, _, _, _ = analyse(name, eng, "pdcfr+", r, cps, conv, secs,
                                   extra={"z_nc_perturbed": eng.nash_conv(z) / eng.range})
        row = dict(row)
        row.update({"round": k, "widened": len(targets), "factor": factor})
        rows.append(row)
        print(f"{name} round {k}: widened {len(targets)}, conv {row['converged']}, settle {row['t_settle']}, "
              f"last {row.get('last_ended')} gap {row.get('last_gap', np.nan):.1e} prob {row.get('last_prob', np.nan):.1e}", flush=True)
    save_part("peel", tag, rows, [], [])
    return tag


def peel(jobs, budget=1_000_000):
    tasks = [(g, 10.0, 4, budget) for g in DOSE_GAMES]
    with Pool(jobs, initializer=lower_priority) as pool:
        for _ in pool.imap_unordered(peel_one, tasks):
            pass
    collect("peel")


def main():
    lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "check":
        check(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300)
    elif what == "runs":
        runs(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what == "cycles":
        cycles(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what == "dose":
        dose(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what == "peel":
        peel(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what == "collect":
        collect(sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
