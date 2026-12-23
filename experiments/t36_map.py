"""Topic 36, P6: the linearised pass of UCF and R/sparse on the changed games (amendments 6 and 7 to the switching test)

    python experiments/t36_map.py check [all]    tests -> results/t36-map-check.txt (about a minute; all: three minutes more, topic 18's long runs)
    python experiments/t36_map.py runs [N]       every version of results/t36-down.csv.gz (N: only N of them, to time it) -> results/t36-map.csv.gz,
                                                 and what became of every window -> results/t36-map-windows.csv
    T36_BESIDE_MATCHES=1 lets `runs` work while the ML session's matches (pokelearn.lookplay) slow the training: see `clear`. Off by default

THE PASS, as src/lab/solver.rs does it (t18_map's docstring, with a weight per infoset and the pace):
    R_p <- d R_p, both players;  s_p = match(R_p + theta_p m_p)
    r_0 = regrets of s_0 against x_1;   R_0 <- f_0 max(R_0 + r_0, 0), m_0 = r_0, new theta_0;   s_0' = match(R_0 + theta_0 m_0)
    r_1 = regrets of s_1 against x_0';  R_1 <- f_1 max(R_1 + r_1, 0), m_1 = r_1, new theta_1
d: the discount; f: the pace's factor per infoset (1 for R/sparse); theta: the weight of the prediction, recorded after each pass.
`exact` is that pass and its exact derivative from a recorded state; `check` compares its outcome with the next recorded state.

THE WINDOW. `lab cycle` on copy 1. A restart is no pass, so everything is read in the longest stretch without one (`first`, `passes`,
`restarts`; a restart that moves nothing by 1e-9 of its sum isn't seen). Passes are iterations without the restart checks. Moments: `early` = after passes 1,001 to 1,300, for versions not solved by then;
`late` = 49,001 to 49,300 for runs unsolved by then, else the last tenth before the solve, 300 passes at most. *Solved*: `to11` of
results/t36-down.csv.gz, the first checkpoint at or below 1e-11. Under SHORT passes a window is too short and has no row.

THE ACTION SET. all: every action whose regret sum is positive after some pass of the window. switching: its sum becomes 0 and positive again, or
the other way round (two changes or more). An action can also be out of play in every other pass (R + theta m below 0) while its sum stays
positive; it doesn't count as switching, and then `grow` takes it as in throughout and `grow_own` doesn't. no_switch: all without those, as if the game didn't have them: the shares and sums are those of the
actions that are left. Two more that weren't asked for. frozen: the switching actions keep their mean share and don't respond, so this map is a
part of all's. tied: all without the actions that lose more than 1e-12 of the range a visit at the largest support (t36_traits, `wide`).
Where a set leaves an infoset nothing (`emptied`), its mean strategy stays and doesn't respond; so do the actions of an infoset whose sum is 0 after
every pass (it has one action only, or was never reached). Only infosets that both players reach have rows; the others move nothing.

THE MAP. The point is the mean of the strategies played in the window, on the set. There t18_map.Local's closed form is used:
    dr_0 = K T_1 dz_1,  dr_1 = -K^T T_0 dz_0,  T = own reach / sum,  the sum being what the strategy is divided by, sum of max(R + theta m, 0).
  h        the largest singular value of T_0^(1/2) K T_1^(1/2), sums: median over the window. `h2` the next one, `edges` how many are above 2/3
  factor   the largest modulus of the eigenvalues of one pass with those sums and the window's mean weights per infoset. In the coordinates of the
           singular vectors the pass is one map of size 3 rank(H) (the last regrets of player 1 are used within the pass only). All directions that
           move no regret are outside of it: they are the null space of H and have eigenvalue 1 exactly. So a neutral direction can't be
           mistaken for a mode. `angle`: its eigenvalue's angle over pi, 1 for a cycle of period two
  passes_factor    the same for single passes with their own sums and weights, the median of 5 evenly spaced ones
  grow     growth per pass of the product of the passes' maps, each with its own sums, weights, discount and pace: the largest modulus of the
           product's eigenvalues to the power 1 / passes. As the sums change, a neutral direction isn't neutral for all passes; its
           eigenvalue is only near 1
  grow_own the same, but an action takes part only in passes in which it is played, and its deviation ends when its sum goes to 0. This is the
           derivative along the run; in `grow` all actions of the set take part throughout
  grows, product_grows, own_grows: above 1 + TOL. `check` shows where TOL comes from; it was fixed before any window of the table was read

AN UNPLAYED ACTION IN THE SET isn't tied at the equilibrium: its regret falls by the same amount each pass until the sum is 0 and it is out. The map leaves out
this constant (it is no derivative) and treats the action as tied and in for good. `check` 5 shows what that does.

THE LARGEST MODE. top1 to top3: the infosets (player, number in the lab's own tree) with the largest shares of the squared change of strategy in `factor`'s
eigenvector, as in t18_cycles; on_switching: the share at infosets with a switching action. h_top1 and so on: the same for h's singular vectors.
"""
import functools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import t34_runs
import t36_games as games
import t36_traits as X
from t17_runs import RESULTS, RULES

T = X.T
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t36/map")
WIDTH, SHORT, EDGE = 300, 30, 2 / 3
EARLY, LATE, JOBS, HOURS = 1000, 49_000, 3, 0.8                             # HOURS: core-hours for all versions together
# Rounding moves a factor of 1 by less than 1e-14. In `check` 4's windows no `factor` and no `grow` lies between 1 + 1e-14 and 1 + 1e-2, and none
# of the settled ones is above 1 + 1e-14. At h = 2/3 with all weights 1, 1e-6 in the factor is 2e-7 in h.
TOL = 1e-6
SETS = ("all", "no_switch", "frozen", "tied")
BESIDE, SLOWEST, SEEN = os.environ.get("T36_BESIDE_MATCHES") == "1", 44.0, {"at": 0.0, "now": 0.0}


# ------------------------------------------------------------------ windows


def discount(t): return t ** 2.3 / (t ** 2.3 + 1.0)


def record(G, tree, rule, start, width):
    """The states after passes start + 1 to start + width. Per player: R, m (pass x sequence), th (pass x infoset); `t` the passes"""
    d = HOME / f"w-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    X.run_lab("cycle", "--jobs", "1", "--games", f"file:{Path(tree).as_posix()}", "--algos", RULES.get(rule, rule), "--steps", str(start), "--window", str(width), "--out", str(d / "w.csv"))
    a = pd.read_csv(d / "w.csv", usecols=["infoset", "action", "instant", "regret"])
    i = pd.read_csv(d / "w.infosets.csv", usecols=["infoset", "scale"])
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    n, k = len(a) // width, len(i) // width
    inf, act, th = a.infoset.values[:n], a.action.values[:n], i.scale.values.reshape(width, k)
    W = SimpleNamespace(t=np.arange(start + 1, start + width + 1), R=[], m=[], th=[])
    for s in G.side:
        first = np.full(k, -1)
        first[s.ids] = s.start
        mine = first[inf] >= 0
        for box, v in ((W.R, a.regret.values), (W.m, a.instant.values)):
            y = np.zeros((width, s.n))
            y[:, first[inf[mine]] + act[mine]] = v.reshape(width, n)[:, mine]
            box.append(y)
        W.th.append(th[:, s.ids])
    return W


def total(s, v):
    """The sums per infoset of the last axis"""
    return np.add.reduceat(v[..., 1:], s.start - 1, axis=-1)


def finish(G, W):
    """Adds z (what the strategy is made of), S (its sum), f (the pace), and `cut`: the passes that a restart follows"""
    w = len(W.t)
    dt = discount(W.t.astype(float))[:, None]
    W.z, W.S, W.f, cut = [], [], [], np.zeros(w - 1, bool)
    for s, R, m, th in zip(G.side, W.R, W.m, W.th):
        z = R * dt
        z[:, 1:] += th[:, s.seq_inf[1:]] * m[:, 1:]
        W.z.append(np.maximum(z, 0.0))
        W.S.append(total(s, W.z[-1]))
        e = np.maximum(R[:-1] * dt[:-1] + m[1:], 0.0)
        was, now = total(s, e), total(s, R[1:])
        f = np.divide(now, was, out=np.ones_like(was), where=(was > 0) & (now > 0))
        f[np.abs(f - 1) < 1e-12] = 1.0
        off = np.abs(R[1:, 1:] - (e[:, 1:] * f[:, s.seq_inf[1:]])) > 1e-9 * np.maximum(now, 1e-300)[:, s.seq_inf[1:]]
        cut |= off.any(axis=1)
        W.f.append(np.vstack([np.ones((1, s.m)), f]))
    W.cut = np.flatnonzero(cut)
    return W


def longest(W):
    """The longest stretch without a restart"""
    edges = np.r_[0, W.cut + 1, len(W.t)]
    k = int(np.diff(edges).argmax())
    a, b = edges[k], edges[k + 1]
    return SimpleNamespace(t=W.t[a:b], **{n: [v[a:b] for v in getattr(W, n)] for n in ("R", "m", "th", "z", "S", "f")})


def played(s, z):
    """The strategies matched to z (pass x sequence); uniform where an infoset has none"""
    S = total(s, z)[..., s.seq_inf[1:]]
    out = np.ones_like(z)
    out[..., 1:] = np.where(S > 0, z[..., 1:] / np.where(S > 0, S, 1.0), 1.0 / s.lens[s.seq_inf[1:]])
    return out


def losing(tree):
    """Per player the actions that lose something at `wide` of the game in this file, which must not be a copy; the sequences are those of its copies"""
    d = HOME / f"wide-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    G = X.Tree(tree, d)
    d.rmdir()
    plans, out = X.settle(G)[1], []
    for p, s in enumerate(G.side):
        c = G.reach(p, plans[1 - p])[s.seq_inf[1:]]
        out.append(np.r_[False, (c > 0) & (G.loss(p, plans[1 - p])[1:] > 1e-12 * G.range * c)])
    return out


def kinds(G, W, lost=None):
    """name -> per player (the actions of the set, those that are played and don't respond), and the actions that switch and that come or go once"""
    up = [R > 0 for R in W.R]
    flips = [(u[1:] != u[:-1]).sum(axis=0) for u in up]
    idle = [np.r_[False, (S == 0).all(axis=0)[s.seq_inf[1:]]] for s, S in zip(G.side, W.S)]
    full, switch, once = [u.any(axis=0) | i for u, i in zip(up, idle)], [f >= 2 for f in flips], [f == 1 for f in flips]
    sets = dict(all=[(a, a & False) for a in full])
    for name, out in (("no_switch", switch), ("frozen", switch), ("tied", lost or [a & False for a in full])):
        sets[name] = []
        for s, a, x in zip(G.side, full, out):
            on = a & ~x
            empty = np.r_[False, (total(s, on.astype(int)) == 0)[s.seq_inf[1:]]]
            sets[name].append((on, a & ~on & (empty | (name == "frozen"))))
    return sets, switch, once


# ------------------------------------------------------------------ the map


class Map:
    """The closed form at the strategies sigma (one a sequence, per player) on the set `on`; `live`: infosets that have a sum in the window;
    `still`: actions that are played and don't respond"""

    def __init__(s, G, on, sigma, live=None, still=None):
        still = still or [o & False for o in on]
        s.G, s.idx, s.inf, s.own, s.share, Ws = G, [], [], [], [], []
        plans, sig = [], []
        for p, a in enumerate(G.side):
            v = np.where(on[p] | still[p], sigma[p], 0.0)
            q = a.behaviour(v, np.zeros(a.n))
            q[0] = 1.0
            sig.append(q)
            plans.append(a.plan(q))
        for p, a in enumerate(G.side):
            reach = G.reach(p, plans[1 - p])
            ok = (reach > 0) & (plans[p][a.parent] > 0)
            if live is not None:
                ok &= live[p]
            col = np.flatnonzero(sig[p] > 0)                               # what is played: the columns of P
            col = col[col > 0]
            i = np.flatnonzero(np.r_[False, (on[p] | still[p])[1:] & ok[a.seq_inf[1:]]])
            row = np.full(a.n, -1)
            row[i] = np.arange(len(i))
            # P[(I, a), s]: how often p goes on from (I, a) to s at or below it; the rows' own sequences come first
            P = np.zeros((len(i), a.n))
            P[row[i], i] = 1.0
            up, w = a.seq_parent[col], sig[p][col].copy()
            while (up > 0).any():
                k = np.flatnonzero((up > 0) & (row[up] >= 0))
                P[row[up[k]], col[k]] = w[k]
                w, up = w * sig[p][up], a.seq_parent[up]
            k = a.seq_inf[i]
            share = sig[p][i]
            _, first, inv = np.unique(k, return_index=True, return_inverse=True)
            mean = np.add.reduceat(share[:, None] * P, first, axis=0)[inv] if len(i) else P
            it = on[p][i]                                                  # the others count in the mean only
            i, k, share = i[it], k[it], share[it]
            Ws.append(((P - mean)[it], (P + mean)[it]))
            s.idx.append(i)
            s.inf.append(k)
            s.own.append(plans[p][a.parent[k]])
            s.share.append(share)
        A = G.A
        s.K = Ws[0][0] @ (A @ Ws[1][0].T)
        s.K[np.abs(s.K) < 1e-13 * (Ws[0][1] @ (abs(A) @ Ws[1][1].T))] = 0.0  # couplings that cancel leave rounding, which tiny sums would blow up
        s.sigma, s.plans = sig, plans

    def scale(s, S):
        """With these sums: H = U h V^T without the directions that move nothing"""
        s.w = [np.sqrt(np.divide(o, S[p][k], out=np.zeros(len(k)), where=S[p][k] > 0)) for p, (o, k) in enumerate(zip(s.own, s.inf))]
        s.H = s.w[0][:, None] * s.K * s.w[1]
        if not s.H.size or not s.H.any():
            s.U, s.h, s.V = np.zeros((len(s.idx[0]), 0)), np.zeros(0), np.zeros((len(s.idx[1]), 0))
            return s
        U, h, V = X.svd(s.H, full_matrices=False)
        r = int((h > 1e-12 * h[0]).sum())
        s.U, s.h, s.V = U[:, :r], h[:r], V[:r].T
        return s

    def one(s, th):
        """One pass on (a, b, beta), the components of T^(1/2) R_0, T^(1/2) R_1 and T^(1/2) m_1 along the singular vectors"""
        r, I, O = len(s.h), np.eye(len(s.h)), np.zeros((len(s.h),) * 2)
        Q = [(B * th[p][s.inf[p]][:, None]).T @ B for p, B in enumerate((s.U, s.V))]
        r0 = s.h[:, None] * np.hstack([O, I, Q[1]])
        a = np.hstack([I, O, O]) + r0
        r1 = -s.h[:, None] * (a + Q[0] @ r0)
        return np.vstack([a, np.hstack([O, I, O]) + r1, r1]), r0

    def largest(s, th, mode=False):
        """The largest modulus of a pass's eigenvalues and its angle over pi; with `mode` the change of strategy it makes, squared, per sequence"""
        if not len(s.h):
            return (np.nan, np.nan, None) if mode else (np.nan, np.nan)
        J, r0 = s.one(th)
        if not mode:
            e = np.linalg.eigvals(J)
            e = e[np.abs(e).argmax()]
            return abs(e), abs(np.angle(e)) / np.pi
        e, v = np.linalg.eig(J)
        k = int(np.abs(e).argmax())
        v, r, e = v[:, k], len(s.h), e[k]
        z = s.U @ v[:r] + th[0][s.inf[0]] * (s.U @ (r0 @ v)) / e, s.V @ v[r:2 * r] + th[1][s.inf[1]] * (s.V @ v[2 * r:])
        return abs(e), abs(np.angle(e)) / np.pi, s.moves(z)

    def moves(s, z):
        """The squared change of every sequence's share for changes z of T^(1/2) (R + theta m)"""
        out = []
        for p, k in enumerate(s.inf):
            y = z[p] * s.w[p] / s.own[p]
            tot = np.zeros(s.G.side[p].m, complex)
            np.add.at(tot, k, y)
            out.append(np.abs(y - s.share[p] * tot[k]) ** 2)
        return out

    def product(s, W, own=False, sums=None):
        """Growth per pass of the product of the passes' maps, on (R_0, R_1, m_1) times the root of T with the median sums: by eigenvalue and by size.
        `sums`: the passes' sums if not W's"""
        n0, n1 = map(len, s.idx)
        n, dim = len(W.t) - 1, n0 + 2 * n1
        if not len(s.h):
            return np.nan, np.nan
        P = np.eye(dim)
        rate, H = [], s.H
        for p, k in enumerate(s.inf):
            med, S = np.divide(s.own[p], s.w[p] ** 2, out=np.zeros(len(k)), where=s.w[p] > 0), (sums or W.S)[p][:, k]
            q = np.divide(med, S, out=np.zeros_like(S), where=S > 0)
            if own:
                q = q * (W.z[p][:, s.idx[p]] > 0)
            rate.append(q)
        stay, dt, log = [W.R[p][:, i] > 0 for p, i in enumerate(s.idx)], discount(W.t.astype(float)), 0.0
        th, f = [W.th[p][:, k][:, :, None] for p, k in enumerate(s.inf)], [W.f[p][:, k][:, :, None] for p, k in enumerate(s.inf)]
        A, B, M = P[:n0].copy(), P[n0:n0 + n1].copy(), P[n0 + n1:].copy()
        for j in range(n):                                                 # from the state after pass j to the one after pass j + 1
            r0 = H @ (rate[1][j][:, None] * (dt[j] * B + th[1][j] * M))
            A = f[0][j + 1] * (dt[j] * A + r0)
            if own:
                A[~stay[0][j + 1]] = 0.0
            r1 = -(H.T @ (rate[0][j + 1][:, None] * (A + th[0][j + 1] * r0)))
            B, M = f[1][j + 1] * (dt[j] * B + r1), r1
            if own:
                B[~stay[1][j + 1]] = 0.0
            if j % 10 == 9 or j == n - 1:
                big = max(np.abs(A).max(), np.abs(B).max(), np.abs(M).max())
                A, B, M, log = A / big, B / big, M / big, log + np.log(big)
        P = np.vstack([A, B, M])
        return tuple(float(np.exp((np.log(max(e, 1e-300)) + log) / n)) for e in (np.abs(np.linalg.eigvals(P)).max(), np.linalg.norm(P, 2)))


def names(G, ids, moves, inf, k=3):
    """The k infosets with the largest shares of `moves`: [(player and number, share)], and every infoset's share"""
    tot = [np.zeros(s.m) for s in G.side]
    for p in (0, 1):
        np.add.at(tot[p], inf[p], moves[p])
    whole = sum(t.sum() for t in tot)
    tot = [t / whole for t in tot]
    flat = sorted(((v, f"P{p + 1}I{ids[G.side[p].ids[i]]}") for p in (0, 1) for i, v in enumerate(tot[p]) if v > 0), reverse=True)[:k]
    return [(n, v) for v, n in flat], tot


def read(G, W, ids, lost=None):
    """The rows of a window: one a set. `lost`: from `losing`"""
    W = longest(finish(G, W))
    if len(W.t) < SHORT:
        return [], len(W.t)
    sets, switch, once = kinds(G, W, lost)
    sigma, th = [played(s, z).mean(axis=0) for s, z in zip(G.side, W.z)], [v.mean(axis=0) for v in W.th]
    rows, seen, full = [], {}, None
    for name in SETS:
        on, still = zip(*sets[name])
        key = b"".join(v.tobytes() for v in on + still)
        if key in seen:                                                    # the same set
            rows.append(dict(seen[key], actions=name))
            continue
        sums = [total(s, z * (o | q)) for s, z, o, q in zip(G.side, W.z, on, still)]
        S, live = [np.median(v, axis=0) for v in sums], [(v > 0).all(axis=0) for v in sums]
        m = Map(G, on, sigma, live, still).scale(S)
        full = full or m
        k = [np.zeros(s.n, bool) for s in G.side]
        for p in (0, 1):
            k[p][full.idx[p]] = True
        count = lambda *sets_: sum(int(np.logical_and.reduce(v).sum()) for v in zip(*sets_))  # noqa: E731
        share = [np.where(b, v, 0.0).max() for b, v in zip(switch, sigma)]
        row = dict(actions=name, first=int(W.t[0]), passes=len(W.t), seqs=sum(map(len, m.idx)), rank=len(m.h), switching=count(switch, k), switching_losing=count(switch, k, lost) if lost else -1,
                   switching_share=max(share), once=count(once, k), switching_unreached=count(switch, [~v for v in k]), emptied=0 if name in ("all", "frozen") else sum(len(np.unique(s.seq_inf[q])) for s, q in zip(G.side, still)),
                   dead=sum(int((~v).sum()) for v in live), weight=float(np.concatenate([th[p][np.unique(m.inf[p])] for p in (0, 1)]).mean()) if len(m.h) else np.nan)
        if len(m.h):
            row |= dict(h=m.h[0], h2=m.h[1] if len(m.h) > 1 else 0.0, edges=int((m.h > EDGE).sum()))
            row["factor"], row["angle"], v = m.largest(th, True)
            for lead, moves in (("", v), ("h_", m.moves((m.U[:, 0], m.V[:, 0])))):
                tops, tot = names(G, ids, moves, m.inf)
                row |= {f"{lead}{a}{j + 1}": x for j, t in enumerate(tops) for a, x in zip(("top", "top_share"), t)}
                row[f"{lead}on_switching"] = sum(tot[p][np.unique(G.side[p].seq_inf[np.flatnonzero(switch[p] & k[p])])].sum() for p in (0, 1))
            each = [m.scale([v[j] for v in sums]).largest([v[j] for v in W.th])[0] for j in np.linspace(0, len(W.t) - 1, 5).astype(int)]
            m.scale(S)
            row["passes_factor"], row["passes_factor_max"] = float(np.median(each)), max(each)
            (row["grow"], row["grow_size"]), (row["grow_own"], row["grow_own_size"]) = m.product(W, sums=sums), m.product(W, True, sums)
        seen[key] = row
        rows.append(row)
    return rows, len(W.t)


# ------------------------------------------------------------------ the pass itself and its exact derivative


def plexes(G):
    """The two sides with the names topic 18's functions use"""
    return [SimpleNamespace(**vars(s), red=s.start - 1, plan=s.plan, match=lambda z, s=s: played(s, np.maximum(z, 0.0)) * np.r_[0.0, np.ones(s.n - 1)]) for s in G.side]


def exact(G, W, j, V=None):
    """From the recorded state after pass j of W: the next state, and its derivative applied to the columns of V, which stacks [dR_0, dm_0, dR_1, dm_1]"""
    M = topic18()
    n0, n1 = G.side[0].n, G.side[1].n
    V = np.zeros((2 * (n0 + n1), 1)) if V is None else V
    d, px = discount(float(W.t[j])), plexes(G)
    wide = lambda p, v: np.r_[0.0, v[G.side[p].seq_inf[1:]]]  # noqa: E731
    t0, t0n, t1, f0, f1 = wide(0, W.th[0][j]), wide(0, W.th[0][j + 1]), wide(1, W.th[1][j]), wide(0, W.f[0][j + 1]), wide(1, W.f[1][j + 1])
    R0, m0, R1, m1 = d * W.R[0][j], W.m[0][j], d * W.R[1][j], W.m[1][j]
    dR0, dm0, dR1, dm1 = d * V[:n0], V[n0:2 * n0], d * V[2 * n0:2 * n0 + n1], V[2 * n0 + n1:]
    s0, ds0 = M._d_match(px[0], R0 + t0 * m0, dR0 + t0[:, None] * dm0)
    s1, ds1 = M._d_match(px[1], R1 + t1 * m1, dR1 + t1[:, None] * dm1)
    x1, dx1 = M._d_plan(px[1], s1, ds1)
    r0, dr0 = M._d_regrets(px[0], s0, ds0, G.A @ x1, G.A @ dx1)
    on = R0 + r0 > 0
    R0, dR0 = f0 * np.maximum(R0 + r0, 0.0), np.where(on[:, None], f0[:, None] * (dR0 + dr0), 0.0)
    q0, dq0 = M._d_match(px[0], R0 + t0n * r0, dR0 + t0n[:, None] * dr0)
    x0, dx0 = M._d_plan(px[0], q0, dq0)
    r1, dr1 = M._d_regrets(px[1], s1, ds1, -(G.AT @ x0), -(G.AT @ dx0))
    on = R1 + r1 > 0
    R1, dR1 = f1 * np.maximum(R1 + r1, 0.0), np.where(on[:, None], f1[:, None] * (dR1 + dr1), 0.0)
    return (R0, r0, R1, r1), np.vstack([dR0, dr0, dR1, dr1])


@functools.lru_cache(maxsize=1)
def topic18():
    import t18_map
    return t18_map


def exact_growth(G, W):
    """The largest modulus of the eigenvalues of the exact derivative over the window, to the power 1 / passes"""
    n0, n1 = G.side[0].n, G.side[1].n
    log, up = 0.0, [R[0] > 0 for R in W.R]
    # the directions there are at the start: sums that are positive, and all last regrets that are there
    keep = np.concatenate([up[0], up[0] | (W.m[0][0] != 0), up[1], up[1] | (W.m[1][0] != 0)])
    w = np.concatenate([np.r_[1.0, np.repeat(np.sqrt(np.maximum(np.median(W.S[p], axis=0), 1e-300)), G.side[p].lens)] for p in (0, 0, 1, 1)])
    V = np.diag(w)[:, keep]
    for j in range(len(W.t) - 1):
        V = exact(G, W, j, V)[1]
        big = np.abs(V / w[:, None]).max()
        V, log = V / big, log + np.log(big)
    e = np.abs(np.linalg.eigvals((V / w[:, None])[keep])).max()
    return float(np.exp((np.log(max(e, 1e-300)) + log) / (len(W.t) - 1)))


# ------------------------------------------------------------------ the runs


def solve(tree, rule, steps):
    """The passes that a run has made at checkpoint `steps`, and its two scores there (of the average and of the last strategies, not over the range)"""
    d = HOME / f"s-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    X.run_lab("run", "--jobs", "1", "--games", f"file:{Path(tree).as_posix()}", "--algos", RULES.get(rule, rule), "--est", "full", "--steps", str(steps), "--at", str(steps),
              "--out", str(d / "curve.csv"), "--events", str(d / "events.csv"))
    r, ev, n = pd.read_csv(d / "curve.csv").iloc[-1], pd.read_csv(d / "events.csv"), steps
    ev = ev[ev.work <= steps]
    if len(ev):                                                            # as in t36_traits.ending: the work less the restart checks
        x = ev.iloc[-1]
        n -= int(x.work - x.step) + int(np.isfinite(x.average)) + int(np.isfinite(x.extrapolated)) + int(x.kind != "check")
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    assert r.steps == steps
    return n, r.nash_conv, r.nash_conv_last


def speed(k):
    """The slower training run's median over its last k iterations in seconds, or None if nothing trains; as t34_runs.training, which takes 4"""
    out = []
    for p in t34_runs.LOGS.glob("*/log.jsonl"):
        if time.time() - p.stat().st_mtime < 300:
            at = [json.loads(x)["secs"] for x in p.read_text(encoding="utf-8").splitlines()[-k - 1:]]
            out += [float(np.median(np.diff(at)))] if len(at) == k + 1 else []
    return max(out, default=None)


def matches():
    """Whether a match of the ML session is running"""
    q = subprocess.run(["powershell", "-NoProfile", "-Command", "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object CommandLine -match 'pokelearn.lookplay').Count"],
                       capture_output=True, text=True, creationflags=X.IDLE)
    return int(q.stdout.strip() or 0) > 0


def clear():
    """Whether another job may start. Without T36_BESIDE_MATCHES: t34_runs' guard, which waits above 25.4 s. With it, and only while a match runs:
    yes up to SLOWEST s an iteration (median of 8), above that no more jobs at all"""
    while BESIDE and time.time() - SEEN["at"] > 60:
        if matches():
            SEEN.update(at=time.time(), now=speed(8) or 0.0)
            if SEEN["now"] > SLOWEST:
                print(f"STOPPED EARLY: training at {SEEN['now']:.1f} s an iteration beside the matches", flush=True)
                return False
        elif (t34_runs.training() or 0.0) <= t34_runs.LIMIT:
            SEEN.update(at=time.time(), now=0.0)
        else:                                                              # between two matches, or just after the last
            time.sleep(30)
    if not BESIDE:
        t34_runs.LOAD["jobs"] = 2                                          # then room() waits instead of taking jobs away
        t34_runs.room()
    return True


def batch(jobs, hours):
    """`version` over the jobs, JOBS at a time, none started after `hours` core-hours or once `clear` says no"""
    todo, out, t = list(jobs), [], time.time()
    with ProcessPoolExecutor(JOBS, initializer=T.lower_priority) as pool:
        busy = set()
        while todo or busy:
            if todo and (time.time() - t) * JOBS > 3600 * hours:
                print(f"STOPPED EARLY: {hours:.2f} core-hours used, {len(todo)} versions not started", flush=True)
                todo = []
            while todo and len(busy) < JOBS:
                if not clear():
                    todo = []
                    break
                busy.add(pool.submit(version, todo.pop(0)))
            done, busy = wait(busy, return_when=FIRST_COMPLETED)
            out += [d.result() for d in done]
            if len(out) % 10 == 0:
                print(f"  {len(out)} of {len(jobs)}, {time.time() - t:.0f} s, training at {speed(8) or 0:.1f} s an iteration", flush=True)
    print(f"{len(out)} of {len(jobs)} versions, {time.time() - t:.0f} s with {JOBS} at a time", flush=True)
    return pd.DataFrame(out)


def part(game, n):
    return HOME / "parts" / f"{'leduc' if game.startswith('leduc') else 'signal'}-{n}.json"


def version(job):
    """All windows of one version of a game: the rows, and a line on each window"""
    game, n, to11 = job
    assert game not in X.HELD, "held back"
    p = part(game, n)
    if p.exists():
        return dict(game=game, n=n, seconds=0.0)
    begin, raw = time.time(), games.removed(game, n) if n else games.base(game)
    plain, tree = HOME / f"plain-{os.getpid()}.tree", HOME / f"copy-{os.getpid()}.tree"
    raw.save(plain)
    games.nudge(raw, 1).save(tree)
    G, rows, notes = X.Tree(tree, HOME), [], []
    try:
        lost, wrong = losing(plain), ""
    except Exception as e:                                                 # then without `tied`
        lost, wrong = None, f"no tied set: {e!r:.200}"
    for rule, moments in (("UCF", ("early", "late")), ("R/sparse", ("late",))):
        done, last = np.inf, None
        if np.isfinite(to11[rule]):
            done, _, last = solve(tree, rule, int(to11[rule]))
        for moment in moments:
            t, note = time.time(), dict(game=game, n=n, rule=rule, moment=moment, passes=0, restarts=0, note=wrong)
            start, width = (EARLY, WIDTH) if moment == "early" else (LATE, WIDTH) if done > LATE + WIDTH else (done - min(WIDTH, done // 10), min(WIDTH, done // 10))
            notes.append(note)
            if moment == "early" and done <= EARLY + WIDTH:
                note["note"] = "solved before"
                continue
            if width < SHORT:
                note.update(passes=width, note="too short")
                continue
            try:
                W = record(G, tree, rule, start, width)
                if start + width == done:                                  # the window ends where the run is solved
                    nc = G.nash_conv([s.plan(np.r_[1.0, played(s, z[-1])[1:]]) for s, z in zip(G.side, finish(G, W).z)]) * G.range
                    assert abs(nc - last) <= 1e-13 * G.range + 1e-6 * last, (nc, last)
                out, passes = read(G, W, raw.ids, lost)
                note.update(passes=passes, restarts=len(W.cut), note=note["note"] if out else "too short", seconds=time.time() - t)
                rows += [dict(game=game, n=n, rule=rule, moment=moment, restarts=len(W.cut), **r) for r in out]
            except Exception as e:                                         # the others go on; the note says what happened
                note.update(note=f"failed: {e!r:.300}")
    plain.unlink()
    tree.unlink()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(f".{os.getpid()}").write_text(json.dumps(dict(rows=rows, notes=notes, seconds=time.time() - begin), default=float))
    p.with_suffix(f".{os.getpid()}").replace(p)
    return dict(game=game, n=n, seconds=time.time() - begin)


def runs(most=None):
    d = pd.read_csv(RESULTS / "t36-down.csv.gz")
    d = d[(d["copy"] == 1) & d.rule.isin(["UCF", "R/sparse"])]
    d = d.pivot(index=["game", "n"], columns="rule", values="to11")
    jobs = [(g, int(n), dict(r)) for (g, n), r in zip(d.index, d.to_dict("records"))]
    if most:                                                               # spread over both games and all sizes of cut
        jobs = [jobs[i] for i in np.random.default_rng(36).permutation(len(jobs))[:most]]
    beside = BESIDE and matches()
    now, most_ = (speed(8) or 0.0, SLOWEST) if beside else (t34_runs.training() or 0.0, 24.7)
    print(f"training at {now:.1f} s an iteration{' beside the matches' if beside else ''}, limit {most_}", flush=True)
    if now > most_ and not all(part(g, n).exists() for g, n, _ in jobs):
        print("not started")
        return
    spent = sum(json.loads(part(g, n).read_text())["seconds"] for g, n, _ in jobs if part(g, n).exists()) / 3600
    new = batch(jobs, HOURS - spent)
    print(f"{(new.seconds > 0).sum()} versions new, {new.seconds.sum() / 3600:.3f} core-hours, {new.seconds.max():.0f} s the slowest")
    if most or len(new) < len(jobs):
        return
    got = [json.loads(part(g, n).read_text()) for g, n, _ in jobs]
    r, w = (pd.DataFrame([x for v in got for x in v[k]]) for k in ("rows", "notes"))
    for name, col in (("grows", "factor"), ("product_grows", "grow"), ("own_grows", "grow_own")):
        r[name] = r[col] > 1 + TOL
    r.to_csv(RESULTS / "t36-map.csv.gz", index=False)
    w.to_csv(RESULTS / "t36-map-windows.csv", index=False)
    print(f"{len(r)} rows, {len(w)} windows")


# ------------------------------------------------------------------ tests


def lab_tree(name, copy=None):
    """(tree of a game by its name, its file); copy k as t36_traits.nudge makes it"""
    f, g = HOME / f"check-{os.getpid()}.tree", HOME / f"check-{os.getpid()}-copy.tree"
    X.run_lab("export", name, str(f))
    if copy is None:
        return X.Tree(f, HOME), f
    X.nudge(f, copy, g)
    return X.Tree(g, HOME), g


def at_states(G, states):
    """The map on every action played, at the mean of these states' strategies and sums, as t18_cycles takes it: states of (t, R, m), all weights 1"""
    W = SimpleNamespace(t=np.array([t for t, _, _ in states]), **{k: [np.array([v[i][p] for v in states]) for p in (0, 1)] for k, i in (("R", 1), ("m", 2))})
    W.th = [np.ones((len(states), s.m)) for s in G.side]
    finish(G, W)
    on = [o for o, _ in kinds(G, W)[0]["all"]]
    m = Map(G, on, [played(s, z).mean(axis=0) for s, z in zip(G.side, W.z)]).scale([v.mean(axis=0) for v in W.S])
    return m, m.largest([v[0] for v in W.th])[0]


def order(eng, G):
    """Per player: topic 18's sequence for each of ours"""
    import t18_runs
    out = []
    for p, a in enumerate(G.side):
        ids, v = t18_runs.infoset_ids(eng, p), np.zeros(a.n, int)
        for i, k in enumerate(ids):
            j = a.where[k]
            v[a.start[j]:][:a.lens[j]] = eng.px[p].red[i] + 1 + np.arange(a.lens[j])
        out.append(v)
    return out


def check(more=False):
    begin, lines, bad = time.time(), [], []

    def say(text, ok=None):
        lines.append(text + ("" if ok is None else "   ok" if ok else "   FAILED"))
        print(lines[-1], flush=True)
        if ok is not None and not ok:
            bad.append(text)

    M = topic18()
    import t18_runs
    HOME.mkdir(parents=True, exist_ok=True)

    say("1. The pass as written here against the next recorded state (largest difference over the range), copies 2")
    for name, rule, start in (("leduc:cap=1+mistake:15:1:1876", "UCF", 1000), ("signal:seed=1777+skew:2:8787", "UCF", 1000), ("leduc:cap=1", "R/sparse", 20_000)):
        G, f = lab_tree(name, 2)
        W = finish(G, record(G, f, rule, start, 40))
        off = [max(np.abs(a - b).max() for a, b in zip(exact(G, W, j)[0], (W.R[0][j + 1], W.m[0][j + 1], W.R[1][j + 1], W.m[1][j + 1]))) / G.range for j in range(39) if j not in W.cut]
        say(f"   {name} {rule}, {len(off)} passes from {start}: {max(off):.1e}", max(off) < 1e-8)

    say("2. Topic 18's numbers (plain pdcfr+): h, and the largest factor. Duels: at its equilibrium nearest to the state, the others at the mean of two states")
    p1 = pd.read_csv(RESULTS / "t18-p1.csv.gz", dtype={"copy": str})
    for r in p1[(p1["copy"] == "1") & p1.game.str.startswith("duel")].itertuples():
        G, _ = lab_tree(r.game)
        eng, x = M.engine(r.game), pd.read_pickle(t18_runs.part("p1raw", r.game, "1"))
        q, F = order(eng, G), M.fixed_point(eng, *x["states"][x["T"]])
        keep = [np.arange(s.n) > 0 for s in G.side]
        S = [F.S[p][eng.px[p].seq_inf[q[p][s.start]]] for p, s in enumerate(G.side)]
        h = Map(G, [F.on[p][k] & o for p, (k, o) in enumerate(zip(q, keep))], [F.s[p][k] * o for p, (k, o) in enumerate(zip(q, keep))]).scale(S).h[0]
        say(f"   {r.game} at {x['T']:,}: h {h:.8f}, stored {r.h_max:.8f}", abs(h / r.h_max - 1) < 1e-7)
    stored = pd.read_csv(RESULTS / "t18-cycles.csv.gz", dtype={"copy": str})
    track = pd.read_csv(RESULTS / "t18-cycles-track.csv.gz", dtype={"copy": str})
    todo = [("leduc+skew:2:883+drop:0.25:838", True), ("leduc:cap=1", more), ("signal:seed=34", more), ("signal:seed=5", more)]
    for name, long in todo:
        G, _ = lab_tree(name)
        eng = M.engine(name)
        q, run = order(eng, G), M.Run(eng)
        a, b = stored[(stored.game == name) & (stored["copy"] == "1") & (stored.point == "cycle")], track[(track.game == name) & (track["copy"] == "1") & (track.T_over_settle.round(6) == 1)]
        for T_, want in ((int(a["T"].iloc[0]), a.h_max.iloc[0]), (int(b["T"].iloc[0]), b.h_max.iloc[0])):
            if T_ > 20_000 and not long:
                continue
            while run.t < T_:
                run.step()
            two = []
            for _ in (0, 1):
                two.append((run.t, [v[k].copy() for v, k in zip(run.R, q)], [v[k].copy() for v, k in zip(run.m, q)]))
                run.step()
            m, e = at_states(G, two)
            say(f"   {name} at {T_:,}: h {m.h[0]:.8f}, stored {want:.8f}; factor {e:.6f}", abs(m.h[0] / want - 1) < 1e-7)

    say("3. The whole map against topic 18's exact derivative of a pass (pass_jacobian) at an exact equilibrium: sums at random over two orders of")
    say("   magnitude, weights at random per infoset (a quarter each 0 and 1); then 59 passes in which sums, weights and pace wander, against `exact`")
    for name in ("kuhn", "duel:seed=9", "leduc:cap=1"):
        G, _ = lab_tree(name)
        on, plans, _ = X.settle(G)
        sg = [a.behaviour(x, np.zeros(a.n)) for a, x in zip(G.side, plans)]
        reach = [G.reach(p, plans[1 - p]) for p in (0, 1)]
        ok = [np.r_[False, on[p][1:] & (reach[p][a.seq_inf[1:]] > 0)] for p, a in enumerate(G.side)]
        eng = SimpleNamespace(px=plexes(G), A=G.A, AT=G.AT)
        for trial in (1, 2):
            rng = np.random.default_rng(trial)
            S = [reach[p] * G.range * 10 ** rng.uniform(-1.5, 0.5, a.m) + 1e-300 for p, a in enumerate(G.side)]
            th = [np.clip(rng.uniform(-0.5, 1.5, a.m), 0, 1) for a in G.side]
            R = [np.r_[0.0, sg[p][1:] * S[p][a.seq_inf[1:]]] for p, a in enumerate(G.side)]  # sg everywhere: elsewhere it holds the equilibrium
            J, _ = M.pass_jacobian(eng, R, [0 * r for r in R], [np.r_[0.0, th[p][a.seq_inf[1:]]] for p, a in enumerate(G.side)], 1.0, ok)
            m, n = Map(G, ok, sg).scale(S), sum(int(o.sum()) for o in ok)
            r, e = len(m.h), list(np.linalg.eigvals(J))
            far = 0.0
            for x in sorted(np.r_[np.linalg.eigvals(m.one(th)[0]), np.ones(n - 2 * r), np.zeros(n - r)], key=lambda x: -abs(x)):
                k = int(np.abs(np.array(e) - x).argmin())
                far = max(far, abs(e.pop(k) - x) / max(1.0, abs(x)))
            t, W = np.arange(1000, 1060), SimpleNamespace(R=[], m=[], th=[], z=[], S=[], f=[])
            W.t, dt = t, discount(t.astype(float))[:, None]
            for p, a in enumerate(G.side):
                w = S[p] * np.exp(np.cumsum(rng.normal(0, 0.01, (60, a.m)), axis=0))
                y = sg[p] * np.c_[np.zeros(60), w[:, a.seq_inf[1:]]]
                for box, v in ((W.R, y), (W.m, 0 * y), (W.th, np.clip(rng.uniform(-0.5, 1.5, (60, a.m)), 0, 1)), (W.z, y * dt), (W.S, w * dt), (W.f, np.vstack([np.ones((1, a.m)), w[1:] / (w[:-1] * dt[:-1])]))):
                    box.append(v)
            g, ex = m.scale([np.median(v, axis=0) for v in W.S]).product(W)[0], exact_growth(G, W)
            say(f"   {name} {trial}: all {len(J)} eigenvalues agree to {far:.0e} (largest {np.abs(np.linalg.eigvals(J)).max():.4f}; {n - 2 * r} neutral directions at 1, none in the map); growth a pass {g:.6f}, exact {ex:.6f}",
                far < 1e-9 and abs(g / ex - 1) < 1e-2)

    say("4. The tolerance, from windows that aren't in the table (copies 2). settled: nothing switches, so nothing may grow; `exact`: the derivative along the run")
    rng, worst = np.random.default_rng(1), 0.0
    for _ in range(200):                                                   # all weights 0: every rotation has modulus 1 as long as h < 2
        (n0, n1), m = rng.integers(5, 50, 2), object.__new__(Map)
        r = min(n0, n1)
        m.U, m.V, m.h, m.inf = np.linalg.qr(rng.normal(size=(n0, r)))[0], np.linalg.qr(rng.normal(size=(n1, r)))[0], 1.9 * 10 ** -rng.uniform(0, 11, r), [np.zeros(n0, int), np.zeros(n1, int)]
        worst = max(worst, abs(m.largest([np.zeros(1)] * 2)[0] - 1))
    say(f"   200 random couplings with all weights 0: the factor is off 1 by {worst:.0e} at most", worst < TOL / 100)
    for name, rule, starts in (("leduc:cap=1", "UCF", (1000, 3000)), ("leduc:cap=1", "R/sparse", (3000,)), ("leduc:cap=1+mistake:15:1:1876", "UCF", (3000,)), ("signal:seed=6675", "UCF", (1000, 2687)),
                               ("leduc:table=5022+noise:0.03:6987", "UCF", (2687,)), ("signal:seed=5745+noise:0.03:3308", "UCF", (2687,))):
        G, f = lab_tree(name, 2)
        for start in starts:
            W = record(G, f, rule, start, WIDTH)
            rows, _ = read(G, W, np.arange(10 ** 6))
            r, ex = {x["actions"]: x for x in rows}, exact_growth(G, longest(W))
            a, quiet = r["all"], r["all"]["switching"] + r["all"]["once"] == 0
            say(f"   {name} {rule} from {start}: {a['switching']} switch; h {a['h']:.3f}; factor - 1 = {a['factor'] - 1:+.1e}, without them {r['no_switch']['factor'] - 1:+.1e}, frozen {r['frozen']['factor'] - 1:+.1e}; "
                f"product {a['grow'] - 1:+.1e}, own {a['grow_own'] - 1:+.1e}, exact {ex - 1:+.1e}{'; settled' if quiet else ''}",
                (not quiet or max(a["factor"], a["grow"]) <= 1 + TOL) and r["frozen"]["h"] <= a["h"] * (1 + 1e-12) and (rule != "R/sparse" or all((x["h"] > EDGE) == (x["factor"] > 1 + TOL) for x in rows)))

    say("5. An unplayed action that loses 0.05 a visit, in a 3x2 game of pennies: weights 1 or 0, sums 3.2, started off the equilibrium by d")
    f = HOME / f"check-{os.getpid()}.tree"
    for c, w in ((3, 1.0), (3, 0.0), (8, 0.0)):
        X.write((1, 0, [(2, 1, [1, -1]), (2, 1, [-1, 1]), (2, 1, [c - 0.05, -c - 0.05])]), f)
        G, both = X.Tree(f, HOME), []
        for third in (True, False):
            m = Map(G, [np.array([0, 1, 1, third], bool), np.array([0, 1, 1], bool)], [np.array([1, 0.5, 0.5, 0]), np.array([1, 0.5, 0.5])]).scale([np.full(1, 3.2)] * 2)
            both.append((m.h[0], m.largest([np.full(1, w)] * 2)[0]))
        text = []
        for d in (1e-6, 1e-2):
            R, m = [np.array([0, 1.6, 1.6, 0]), 3.2 * np.array([0, 0.5 + d, 0.5 - d])], [np.zeros(4), np.zeros(3)]
            far = []
            for _ in range(2000):                                          # no discount: t is huge
                W = SimpleNamespace(t=np.array([1e12]), R=[r[None] for r in R], m=[x[None] for x in m], th=[np.full((2, 1), w)] * 2, f=[np.ones((2, 1))] * 2)
                R[0], m[0], R[1], m[1] = exact(G, W, 0)[0]
                far.append(abs(R[1][1] / R[1][1:].sum() - 0.5))
            text.append(f"d {d:g}: {max(far[:50]):.0e} in passes 1-50, {max(far[-50:]):.0e} in the last 50, its sum is {R[0][3]:.1g}")
        say(f"   swing {c}, weights {w:g}: in the set h {both[0][0]:.3f}, factor {both[0][1]:.3f}; left out {both[1][0]:.3f}, {both[1][1]:.3f}. The run: {'; '.join(text)}")
    rng, hides, makes, less = np.random.default_rng(0), 0, 0, 0
    for _ in range(5000):
        (a, b), m = rng.integers(2, 6, 2), object.__new__(Map)
        H, th = rng.normal(size=(a, b)) * 10 ** rng.uniform(-1.5, 0.3), [np.clip(rng.uniform(-0.5, 1.5, k), 0, 1) for k in (a, b)]
        e = []
        for rows in (a, a - 1):
            m.U, m.h, v = np.linalg.svd(H[:rows], full_matrices=False)
            m.V, m.inf = v.T, [np.arange(rows), np.arange(b)]
            e.append(m.largest(th)[0])
        hides, makes, less = hides + (e[1] > 1 + TOL >= e[0]), makes + (e[0] > 1 + TOL >= e[1]), less + (e[1] > 1 + TOL and e[0] < e[1] * (1 - 1e-9))
    say(f"   5000 random couplings with unequal weights, with and without one more action: it hides the only growing modes in {hides}, makes the first one in {makes}, makes the largest factor smaller in {less}", hides == 0)
    for f in HOME.glob(f"check-{os.getpid()}*"):
        f.unlink()
    say(f"{len(bad)} of the checks FAILED" if bad else "all checks passed")
    print(f"{time.time() - begin:.0f} s")
    (RESULTS / "t36-map-check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return bool(bad)


if __name__ == "__main__":
    T.lower_priority()
    what, *rest = sys.argv[1:] or [""]
    if what == "check":
        sys.exit(check(bool(rest)))
    elif what == "runs":
        runs(int(rest[0]) if rest else None)
    else:
        sys.exit(__doc__)
