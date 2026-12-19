"""E12: why some flat games resist restarts

    python analysis/e12_resist.py [MAX_SEQUENCES]     (default 2100)
    python analysis/e12_resist.py margins [MAX_SEQUENCES]
    python analysis/e12_resist.py sharpness [MAX_SEQUENCES]

For E11's 69 stalled games (`pdcfr+` short of the floor at 5,000 iterations in E9) with at
most MAX_SEQUENCES sequences per player, on analysis/prototype.py's sequence form:

dynamics  PDCFR+ for 5,000 iterations, then: the last iterate's NashConv, the average's, and
          that of the midpoint of the last two iterates (far below both when the iterates
          alternate between two points); per infoset, how much the strategy moved in the last
          iteration, and the regrets' sum over the size of the regrets the iteration added
          (the inverse of the step the strategy takes: small means each iteration's regrets
          swing the strategy, large means they barely move it)
polish    from the average at 1,000, 2,000 and 5,000 iterations: guess the support (actions
          whose behaviour probability is above tau), solve the equilibrium conditions on it
          (analysis/equilibria.py's sequence form: flows, and indifference on the support, for
          both players), taking from the average whatever they leave free, and keep the best
          NashConv over tau in {1e-2, 1e-3, 1e-4}. It recovers an equilibrium exactly once the
          support is right.
lp        whether the equilibrium is unique and the smallest probability an equilibrium
          sequence has (at most 400 sequences)

Writes results/e12-resist.csv (cached by game).

margins   at the LP's equilibrium, how far each unplayed action (at an infoset its player
          reaches) falls short of the best in counterfactual value, over the payoff range: how
          many tie (within 1e-11), the smallest shortfall above that and the 10th percentile.
          Writes results/e12-margins.csv (cached by game).

sharpness NashConv over the L1 distance to the set of equilibria (by LP), at the points
          PDCFR+ visits in 3,000 iterations: the smallest bounds the game's sharpness, which
          sets the linear rate of restarted first-order methods. Writes
          results/e12-sharpness.csv (cached by game).

oracle    python analysis/e12_resist.py oracle [ITERATIONS] [GAME ...]   (default 20,000; the
          14 games both restart rules leave short of 1e-13 at 50,000 iterations)
          PDCFR+ on the game, and on the game cut down to the actions the LP's equilibrium
          plays at the infosets it reaches, until NashConv in the full game is 1e-13 of the
          range: if the second is fast, finding the support is what takes the time. Writes
          results/e12-oracle.csv (cached by game).

settle    python analysis/e12_resist.py settle ITERATIONS GAME ...
          PDCFR+ until its last iterate's NashConv is 1e-13 of the range (at most ITERATIONS
          iterations), then on to 1.5 times that; at 16 checkpoints a decade, the last
          iterate's and the average's NashConv, how many sequences the last iterate plays
          that the final iterate doesn't or misses (at infosets the final iterate reaches,
          played meaning above 1e-9), and the L1 distance to the final plans. Appends to
          results/e12-settle.csv.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import prototype as pt  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "e12-resist.csv"
TAUS = (1e-2, 1e-3, 1e-4)


def stalled():
    """E11's 69 games, with each rule's NashConv over the payoff range at 50,000 iterations"""
    d = pd.read_csv(RESULTS / "e11-long.csv.gz")
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    d = d[d.steps <= 50_005]
    last = d.sort_values("steps").groupby(["game", "rule"]).tail(1).copy()
    last["relative"] = np.minimum(last.nash_conv, last.nash_conv_last) / f.loc[last.game, "range"].values
    p = last.pivot(index="game", columns="rule", values="relative")
    names = {"pcfr+": "pcfr+", "pdcfr+": "pdcfr+", "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10": "R",
             "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse": "R/sparse"}
    p = p.rename(columns=names)
    p["sequences"] = f.loc[p.index, ["sequences_p1", "sequences_p2"]].max(axis=1)
    return p


def support(g, plans, tau):
    out = []
    for p in (0, 1):
        x, tp = plans[p], g.tp[p]
        keep = np.zeros(tp.n, bool)
        keep[0] = True
        for parent, seqs in tp.infosets:
            if keep[parent] and x[parent] > 0:
                keep[seqs[x[seqs] / x[parent] > tau]] = True
        out.append(keep)
    return out


def polish(g, plans, tau):
    """The equilibrium conditions on the support guessed from `plans` (realisation plans):
    E x = e and F y = f on the support's rows, (E^T p - A y)_i = 0 for i in P1's support and
    (A^T x - F^T q)_j = 0 for j in P2's; from `plans` and the duals that fit them best, the
    smallest correction that satisfies them. Returns the result's NashConv and its plans."""
    sf = g.sf
    S = support(g, plans, tau)
    E, e, infE = sf.constraints(0)
    F, f, infF = sf.constraints(1)
    E, F, A = E.toarray(), F.toarray(), g.A
    rowsE = [0] + [k + 1 for k, inf in enumerate(infE) if S[0][sf.parent[0][inf]]]
    rowsF = [0] + [k + 1 for k, inf in enumerate(infF) if S[1][sf.parent[1][inf]]]
    s1, s2 = np.nonzero(S[0])[0], np.nonzero(S[1])[0]
    n1, n2, m1, m2 = len(s1), len(s2), len(rowsE), len(rowsF)
    M = np.zeros((m1 + m2 + n1 + n2, n1 + n2 + m1 + m2))
    b = np.zeros(m1 + m2 + n1 + n2)
    ES, FS, AS = E[np.ix_(rowsE, s1)], F[np.ix_(rowsF, s2)], A[np.ix_(s1, s2)]
    M[:m1, :n1] = ES
    b[:m1] = e[rowsE]
    M[m1:m1 + m2, n1:n1 + n2] = FS
    b[m1:m1 + m2] = f[rowsF]
    M[m1 + m2:m1 + m2 + n1, n1 + n2:n1 + n2 + m1] = ES.T
    M[m1 + m2:m1 + m2 + n1, n1:n1 + n2] = -AS
    M[m1 + m2 + n1:, :n1] = AS.T
    M[m1 + m2 + n1:, n1 + n2 + m1:] = -FS.T
    xr, yr = plans[0][s1], plans[1][s2]
    pr = np.linalg.lstsq(ES.T, AS @ yr, rcond=None)[0]
    qr = np.linalg.lstsq(FS.T, AS.T @ xr, rcond=None)[0]
    z = np.concatenate([xr, yr, pr, qr])
    sol = z + np.linalg.lstsq(M, b - M @ z, rcond=1e-12)[0]
    out = []
    for p, (idx, vals) in enumerate(((s1, sol[:n1]), (s2, sol[n1:n1 + n2]))):
        full = np.zeros(g.tp[p].n)
        full[idx] = np.maximum(vals, 0.0)
        # behaviour from the result where it reaches with some mass, else from `plans`
        behaviour = []
        for (parent, seqs), ref in zip(g.tp[p].infosets, g.tp[p].behaviour(plans[p])):
            mass = full[seqs].sum()
            behaviour.append(full[seqs] / mass if full[parent] > 1e-12 and mass > 0 else ref)
        out.append(g.tp[p].plan(behaviour))
    return g.nash_conv(out), out


def lp_measures(g):
    """Whether P1's and P2's equilibrium strategies are unique, and the smallest positive
    probability of a sequence some equilibrium plays, over the payoff range"""
    unique, smallest = True, np.inf
    for p in (0, 1):
        value, _ = g.sf.solve(p)
        ranges = g.sf.ranges(p, value)
        unique &= bool((ranges[:, 1] - ranges[:, 0] <= 1e-6).all())
        top = ranges[:, 1]
        smallest = min(smallest, top[top > 1e-9].min())
    return unique, smallest


def completed(g, p, plans):
    """Player p's behaviour: the equilibrium's where its own equilibrium plan reaches, and a
    best response against the other's equilibrium plan below the actions it never plays.
    (behaviour() alone plays uniformly there, which undervalues those actions.)"""
    tp, own = g.tp[p], plans[p]
    sigma = tp.behaviour(own)
    u = g.gradient(p, plans[1 - p]).copy()
    for i in range(len(tp.infosets) - 1, -1, -1):
        parent, seqs = tp.infosets[i]
        q = u[seqs]
        if own[parent] <= 1e-12:
            sigma[i] = np.zeros(len(seqs))
            sigma[i][np.argmax(q)] = 1.0
        u[parent] += sigma[i] @ q
    return sigma


def margins(g):
    """At the LP's equilibrium: per player and infoset that the player's own equilibrium play
    reaches, each unplayed action's shortfall from the infoset's best action in
    counterfactual value (with a best response below it), over the payoff range. Returns
    (shortfalls at most 1e-11, the smallest above, the 10th percentile above), pooled over
    both players."""
    x, y = g.solution()
    found = []
    for p, (own, other) in enumerate(((x, y), (y, x))):
        tp = g.tp[p]
        sigma = completed(g, p, (x, y))
        r, _ = tp.regrets(sigma, g.gradient(p, other))
        for (parent, seqs), ri in zip(tp.infosets, r):
            if own[parent] <= 1e-12:
                continue
            best = ri.max()
            for k in range(len(seqs)):
                if own[seqs[k]] <= 1e-12 * own[parent]:
                    found.append((best - ri[k]) / g.range)
    found = np.array(found)
    above = found[found > 1e-11]
    return int((found <= 1e-11).sum()), (above.min() if len(above) else np.nan), (np.percentile(above, 10) if len(above) else np.nan)


def margin_table(limit):
    """margins() for every stalled game with at most `limit` sequences: results/e12-margins.csv
    (cached by game)"""
    out = RESULTS / "e12-margins.csv"
    p = stalled()
    done = set(pd.read_csv(out).game) if out.exists() else set()
    for game in p.sort_values("sequences").index:
        if p.loc[game, "sequences"] > limit or game in done:
            continue
        t0 = time.time()
        g = pt.Game(game)
        ties, smallest, p10 = margins(g)
        # the margins mean something only well above the LP solution's own error
        row = {"game": game, "sequences": max(g.tp[0].n, g.tp[1].n), "ties": ties, "smallest": smallest, "p10": p10,
               "lp_nash_conv": g.nash_conv(g.solution()) / g.range, "seconds": time.time() - t0}
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{game}: smallest margin {smallest:.1e} ({row['seconds']:.0f}s)", flush=True)


def distance(g, p, value, plan, tol):
    """The L1 distance from player p's realisation plan to the set of p's equilibrium plans
    (those within tol of the game's value)"""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, identity, vstack
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = g.sf.lp(p)
    nq = A_ub.shape[1] - nx
    eye = identity(nx, format="csr")
    rows = vstack([hstack([A_ub, csr_matrix((A_ub.shape[0], nx))]),
                   hstack([csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1)), csr_matrix((1, nx))]),
                   hstack([eye, csr_matrix((nx, nq)), -eye]),
                   hstack([-eye, csr_matrix((nx, nq)), -eye])]).tocsr()
    b = np.concatenate([b_ub, [-(value - tol)], plan, -plan])
    eq = hstack([A_eq, csr_matrix((A_eq.shape[0], nx))]).tocsr()
    c = np.concatenate([np.zeros(nx + nq), np.ones(nx)])
    r = linprog(c, A_ub=rows, b_ub=b, A_eq=eq, b_eq=b_eq, bounds=bounds + [(0, None)] * nx, method="highs")
    assert r.status == 0, r.message
    return r.fun


def sharpness(name, iterations=3000):
    """How fast NashConv grows with the distance to the equilibria, at the points PDCFR+
    visits: NashConv over the payoff range per unit of L1 distance (both players' plans),
    at the average and the last iterate after 100, 300, 1,000 and 3,000 iterations. The
    smallest of these bounds the game's sharpness from above."""
    t0 = time.time()
    g = pt.Game(name)
    values = [g.sf.solve(p)[0] for p in (0, 1)]
    tol = 1e-11 * g.range
    run = pt.Run(g, pt.Rule(alpha=2.3))
    found = []
    for t in range(1, iterations + 1):
        run.step()
        if t not in (100, 300, 1000, 3000):
            continue
        for kind, plans in (("average", run.average()), ("last", run.plans)):
            gap = g.nash_conv(plans) / g.range
            if gap < 1e-9:
                continue
            d = sum(distance(g, p, values[p], plans[p], tol) for p in (0, 1))
            if d > 1e-9:
                found.append((gap / d, t, kind, gap, d))
    row = {"game": name, "sequences": max(g.tp[0].n, g.tp[1].n), "seconds": 0.0}
    if found:
        ratio, t, kind, gap, d = min(found)
        row.update({"sharpness": ratio, "at": t, "kind": kind, "nash_conv": gap, "distance": d,
                    "sharpness_median": float(np.median([f[0] for f in found]))})
    row["seconds"] = time.time() - t0
    return row


def sharpness_table(limit):
    out = RESULTS / "e12-sharpness.csv"
    p = stalled()
    done = set(pd.read_csv(out).game) if out.exists() else set()
    for game in p.sort_values("sequences").index:
        if p.loc[game, "sequences"] > limit or game in done:
            continue
        row = sharpness(game)
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{game}: sharpness {row.get('sharpness', np.nan):.1e} ({row['seconds']:.0f}s)", flush=True)


class Restricted(pt.Run):
    """A run that plays only the actions in masks[p][i] at each infoset (all where it is
    None), a run on the game with the other actions taken out, and plays fixed[p][i] where
    that isn't None"""

    def __init__(self, game, rule, masks, fixed=None):
        self.masks = masks
        self.fixed = fixed
        super().__init__(game, rule)

    def strategy(self, p, R, m):
        out = []
        for i, (Ri, mi) in enumerate(zip(R, m)):
            if self.fixed is not None and self.fixed[p][i] is not None:
                out.append(self.fixed[p][i])
                continue
            v = Ri + mi if self.rule.predict else Ri
            s = np.maximum(self.bound(v, self.scale[p][i]), 0.0)
            mask = self.masks[p][i]
            if mask is not None:
                s = np.where(mask, s, 0.0)
            total = s.sum()
            if total > 0:
                out.append(s / total)
            else:
                base = np.ones(len(s)) if mask is None else mask.astype(float)
                out.append(base / base.sum())
        return out


def equilibrium_masks(g, threshold=1e-9, ties=True):
    """At each infoset its player's own equilibrium play reaches, the actions the LP's
    equilibrium plays (behaviour probability above threshold) and, with `ties`, those that
    fall short of the best by at most 1e-11 of the range in counterfactual value; None at the
    others. Taking out only actions that do strictly worse leaves the other player's set of
    equilibrium strategies as it is when the equilibrium is unique, since their constraints
    don't bind there; taking out a tied one can free the other player to drift."""
    out = []
    plans = g.solution()
    for p, own in enumerate(plans):
        tp = g.tp[p]
        r, _ = tp.regrets(completed(g, p, plans), g.gradient(p, plans[1 - p]))
        masks = []
        for (parent, seqs), ri in zip(tp.infosets, r):
            if own[parent] <= 1e-12:
                masks.append(None)
                continue
            keep = own[seqs] > threshold * own[parent]
            if ties:
                keep |= ri.max() - ri <= 1e-11 * g.range
            masks.append(keep)
        out.append(masks)
    return out


def unreached_play(g, scale=1e-12):
    """The LP equilibrium's behaviour at each infoset its own player's equilibrium play
    reaches but the other player's doesn't (every action's counterfactual value against the
    other's equilibrium plan is 0): there it holds back the other player's unplayed actions,
    and a run on the game cut down to the equilibrium's support never reaches it to learn
    that. None at the other infosets."""
    out = []
    plans = g.solution()
    for p in (0, 1):
        tp, own = g.tp[p], plans[p]
        sigma = tp.behaviour(own)
        u = g.gradient(p, plans[1 - p]).copy()
        values = [None] * len(tp.infosets)
        for i in range(len(tp.infosets) - 1, -1, -1):
            parent, seqs = tp.infosets[i]
            values[i] = u[seqs].copy()
            u[parent] += sigma[i] @ values[i]
        out.append([sigma[i] if own[parent] > 1e-12 and np.abs(values[i]).max() <= scale * g.range else None
                    for i, (parent, _) in enumerate(tp.infosets)])
    return out


def oracle(name, iterations):
    """PDCFR+ on the game; on the game cut down to the LP equilibrium's support (at the
    infosets that equilibrium reaches); and on that game with the equilibrium's play fixed
    where the other player's equilibrium play doesn't reach. Each until its NashConv in the
    full game is 1e-13 of the range or `iterations`: rows at 40 geometrically spaced
    iterations."""
    g = pt.Game(name)
    masks = equilibrium_masks(g)
    fixed = unreached_play(g)
    cut = sum(int((~m).sum()) for ms in masks for m in ms if m is not None)
    held = sum(f is not None for fs in fixed for f in fs)
    marks = set(np.unique(np.round(np.logspace(0, np.log10(iterations), 40)).astype(int)).tolist())
    rows = []
    for kind in ("support", "support+unreached", "full"):
        t0 = time.time()
        rule = pt.Rule(alpha=2.3)
        run = (pt.Run(g, rule) if kind == "full" else
               Restricted(g, rule, masks, fixed if kind == "support+unreached" else None))
        for t in range(1, iterations + 1):
            run.step()
            if t not in marks:
                continue
            last, average = g.nash_conv(run.plans) / g.range, g.nash_conv(run.average()) / g.range
            rows.append({"game": name, "kind": kind, "t": t, "last": last, "average": average, "cut": cut, "held": held,
                         "sequences": max(g.tp[0].n, g.tp[1].n), "seconds": time.time() - t0})
            if min(last, average) <= 1e-13:
                break
    return rows


def oracle_table(iterations, games):
    """oracle() for `games` (default: the 14 that resist both restart rules at 50,000
    iterations): results/e12-oracle.csv (cached by game)"""
    out = RESULTS / "e12-oracle.csv"
    if not games:
        p = stalled()
        games = list(p[(p["R/sparse"] > 1e-13) & (p["R"] > 1e-13)].sort_values("sequences").index)
    done = set(pd.read_csv(out).game) if out.exists() else set()
    for game in games:
        if game in done:
            continue
        rows = oracle(game, iterations)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        r = pd.DataFrame(rows)
        ends = {k: x.iloc[-1] for k, x in r.groupby("kind")}
        print(f"{game}: " + "; ".join(f"{k} {min(e['last'], e['average']):.1e} at {int(e['t'])} ({e['seconds']:.0f}s)"
                                      for k, e in ends.items()), flush=True)


def settle(name, iterations, per_decade=16, floor=1e-13, played=1e-9):
    """PDCFR+ until its last iterate's NashConv is `floor` of the range (and on for half as
    long again, so the support it ends on has settled) or `iterations`. At geometrically
    spaced checkpoints: NashConv, and how far the iterate is from where the run ends: the
    sequences whose action it plays (behaviour probability above `played`) where the final
    iterate doesn't or the reverse, at infosets the final iterate reaches, and the L1
    distance between the two plans."""
    g = pt.Game(name)
    run = pt.Run(g, pt.Rule(alpha=2.3))
    marks = set(np.unique(np.round(np.logspace(0, np.log10(iterations), per_decade * int(np.ceil(np.log10(iterations))) + 1)).astype(int)).tolist())
    seen, collapsed, t0 = [], None, time.time()

    def support():
        out = []
        for p in (0, 1):
            s = np.zeros(g.tp[p].n, bool)
            s[0] = True
            for (_, seqs), sig in zip(g.tp[p].infosets, run.sigma[p]):
                s[seqs] = sig > played
            out.append(s)
        return out

    for t in range(1, iterations + 1):
        run.step()
        if t not in marks and not (collapsed and t == int(1.5 * collapsed)):
            continue
        last = g.nash_conv(run.plans) / g.range
        seen.append((t, last, g.nash_conv(run.average()) / g.range, support(), [x.copy() for x in run.plans]))
        if collapsed is None and last <= floor:
            collapsed = t
        if collapsed and t >= 1.5 * collapsed:
            break
    _, _, _, final, plans = seen[-1]
    rows = []
    for t, last, average, s, x in seen:
        wrong = 0
        for p in (0, 1):
            reached = np.zeros(g.tp[p].n, bool)
            for parent, seqs in g.tp[p].infosets:
                if plans[p][parent] > 1e-9:
                    reached[seqs] = True
            wrong += int((s[p] != final[p])[reached].sum())
        rows.append({"game": name, "t": t, "last": last, "average": average, "wrong": wrong,
                     "distance": sum(np.abs(a - b).sum() for a, b in zip(x, plans)),
                     "collapsed": collapsed or np.nan, "sequences": max(g.tp[0].n, g.tp[1].n), "seconds": time.time() - t0})
    return rows


def settle_table(iterations, games):
    out = RESULTS / "e12-settle.csv"
    done = set(pd.read_csv(out).game) if out.exists() else set()
    for game in games:
        if game in done:
            continue
        r = pd.DataFrame(settle(game, iterations))
        r.to_csv(out, mode="a", header=not out.exists(), index=False)
        clean = np.flip(np.cumprod(np.flip(r.wrong.to_numpy() == 0))).astype(bool)  # no wrong sequence from here on
        settled = r.t[clean].min() if clean[-1] else np.nan
        print(f"{game}: collapsed at {r.collapsed.iloc[0]}, support settled at {settled}, end {r.t.iloc[-1]} "
              f"({r.seconds.iloc[-1]:.0f}s)", flush=True)


def diagnose(name, lp_limit=400):
    t0 = time.time()
    g = pt.Game(name)
    run = pt.Run(g, pt.Rule(alpha=2.3))
    polished = {}
    # the polish solves a dense system of up to about twice the sequences: on bigger games
    # only at the end, with the two coarser thresholds
    small = max(g.tp[0].n, g.tp[1].n) <= lp_limit
    for t in range(1, 5001):
        if t == 5000:
            before = ([x.copy() for x in run.plans], [list(map(np.copy, s)) for s in run.sigma])
        run.step()
        if t in ((1000, 2000, 5000) if small else (5000,)):
            average = run.average()
            polished[t] = min(polish(g, average, tau)[0] for tau in (TAUS if small else TAUS[:2]))
    plans, last = run.plans, before[0]
    moved, inertia = [], []
    for p in (0, 1):
        for i in range(len(g.tp[p].infosets)):
            size = np.abs(run.m[p][i]).sum()
            if size > 0 and plans[p][g.tp[p].infosets[i][0]] > 1e-9:
                moved.append(np.abs(run.sigma[p][i] - before[1][p][i]).sum())
                inertia.append(run.R[p][i].sum() / size)
    moved, inertia = np.array(moved), np.array(inertia)
    swinging = moved > 0.05
    row = {
        "game": name,
        "sequences": max(g.tp[0].n, g.tp[1].n),
        "range": g.range,
        "last": g.nash_conv(plans) / g.range,
        "average": g.nash_conv(run.average()) / g.range,
        "midpoint": g.nash_conv([(a + b) / 2 for a, b in zip(plans, last)]) / g.range,
        "swinging": swinging.mean(),
        "inertia_swinging": np.median(inertia[swinging]) if swinging.any() else np.nan,
        "inertia_median": np.median(inertia),
        "inertia_q90": np.percentile(inertia, 90),
        "polish_1000": polished.get(1000, np.nan) / g.range,
        "polish_2000": polished.get(2000, np.nan) / g.range,
        "polish_5000": polished[5000] / g.range,
    }
    if row["sequences"] <= lp_limit:
        row["unique"], row["smallest"] = lp_measures(g)
    row["seconds"] = time.time() - t0
    return row


def main():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    if sys.argv[1:2] == ["margins"]:
        margin_table(int(sys.argv[2]) if len(sys.argv) > 2 else 2100)
        return
    if sys.argv[1:2] == ["sharpness"]:
        sharpness_table(int(sys.argv[2]) if len(sys.argv) > 2 else 2100)
        return
    if sys.argv[1:2] == ["oracle"]:
        oracle_table(int(sys.argv[2]) if len(sys.argv) > 2 else 20000, sys.argv[3:])
        return
    if sys.argv[1:2] == ["settle"]:
        settle_table(int(sys.argv[2]), sys.argv[3:])
        return
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 2100
    p = stalled()
    done = set(pd.read_csv(OUT).game) if OUT.exists() else set()
    games = [g for g in p.sort_values("sequences").index if p.loc[g, "sequences"] <= limit and g not in done]
    for game in games:
        row = diagnose(game)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"{game}: last {row['last']:.1e} average {row['average']:.1e} midpoint {row['midpoint']:.1e} "
              f"swinging {row['swinging']:.0%} polish {row['polish_5000']:.1e} ({row['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
