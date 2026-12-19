"""Topic 02: cheap and local measures of sharpness, against the LP's

    python experiments/t02_sharpness.py lp [JOBS] [GAME...]      per-game LP work (default 6 processes)
    python experiments/t02_sharpness.py hoffman [JOBS] [GAME...]  exact Hoffman constants, where feasible
    python experiments/t02_sharpness.py runs [JOBS]               `lab run` of pdcfr+ with restarts
    python experiments/t02_sharpness.py cycle [JOBS]              `lab cycle` records, E16's crawl test

On the 136 LP-solvable mixed games (results/sharpness.csv). The reference is
analysis/sharpness.py's sharpness: 0.9e-5 over the largest growth, between delta = 1e-6 and
1e-5 of the payoff range below the value, of a sequence's probability range over the
strategies that guarantee within delta.

lp (results/t02-games.csv, t02-perturb.csv, t02-infosets.csv):
- P1, payoff-perturbation stability. Every terminal's payoff gets normal noise of deviation
  S times the payoff range (S = 1e-6, 1e-5, 1e-4, 1e-3; seeds 0-7 per S, numpy's
  default_rng(1000 * k + seed)), as the lab's `noise:S` transform does but in Python on the
  exported tree. Each player's maxmin LP is re-solved, and the perturbed solution's distance
  (L-infinity, realisation plans) to the ORIGINAL equilibrium set (the strategies that
  guarantee within 1e-9 of the range of the value) is one LP. Distance to the set, not to a
  point, so non-unique equilibria are handled.
- P4, face sharpness. The game restricted to the support of the interior equilibrium
  (experiments/t01_profiles.py's star_int: the union of every equilibrium's support), for
  both players: own sequences outside it held at 0, the opponent's constraints for
  sequences outside it dropped. Then sharpness.py's measurement, unchanged, on that LP.
  A check: the restricted game's value equals the full game's.
- P3/P6, punishability. At a profile, for each infoset I of player p that p's own play
  reaches (x(parent) > 1e-9) and each action a it doesn't already play with certainty,
  sigma_I moves toward a (sigma_I + eps (e_a - sigma_I)). At the cheap profile, `pdcfr+`'s
  last iterate after 1,000 iterations (t01's implementation, which matches `lab run`), one
  best-response pass gives the loss L at eps = 1e-4 (p's guarantee before minus after, over
  the payoff range), and the punishability is L over the sequence-space move, eps x(parent)
  max|e_a - sigma_I| (the L-infinity norm sharpness.py uses); rates under 1e-9 are free.
  At star_int it is exact (punishability_lp): the rate from the opponent's best-response
  face (the opponent strategies inside its interior support), per unit move (`punish`) and
  per unit distance from the equilibrium set's affine hull (`punish_dist`); the one-pass
  numbers there are kept as *_pass (they are polluted by star_int's ~1e-9 slack at rarely
  reached infosets).

hoffman (results/t02-hoffman.csv): P5, the Hoffman constant of each player's equilibrium-set
  system (see hoffman_system and hoffman), exact where Berge's enumeration finishes within
  30 s per player, else a lower bound; games with at most 100 sequences (both players).

runs (results/t02-runs.csv): P2, `pdcfr+` with restarts to 20,000 iterations, 200
  checkpoints per decade.

cycle (results/t02-crawl.csv; raw records in T02_SCRATCH, default
  F:/claude-hdd-scratch/rust_mc_cfr-lab/t02, about 3 GB): P6, `lab cycle` from 999 for 401
  iterations under the quarter (E16's rule), `pdcfr+` and `pdcfr+/gainp:10:0.6`, and E16's
  crawl test per infoset.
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
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import equilibria  # noqa: E402
import prototype  # noqa: E402
import importlib.util  # noqa: E402

# experiments/t01_profiles.py (analysis/ has a module of the same name)
_spec = importlib.util.spec_from_file_location("t01_experiment", ROOT / "experiments" / "t01_profiles.py")
t01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t01)

LAB = str(ROOT / "target-alt2" / "release" / "lab")
equilibria.LAB = LAB
RESULTS = ROOT / "results"
SCRATCH = Path(os.environ.get("T02_SCRATCH", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\t02"))
DELTAS = (1e-6, 1e-5)  # sharpness.py's
NOISE = (1e-6, 1e-5, 1e-4, 1e-3)
SEEDS = range(8)
SLACK = 1e-9  # of the range: the equilibrium set's tolerance
EPS = 1e-4
FREE = 1e-9
HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
RESTART = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
QUARTER = "pdcfr+/guess:cur:1:0.25"
GAINP = "pdcfr+/gainp:10:0.6"
BELOW_NORMAL = 0x4000
HOFFMAN_MAX = 100  # Hoffman constants only for games with at most this many sequences (both players)


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), BELOW_NORMAL)


def games_136():
    return sorted(pd.read_csv(RESULTS / "sharpness.csv").game)


def load(name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True)
        raw = equilibria.load(path)
    tree = t01.Tree(raw)
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    game.range = tree.range
    return raw, tree, game


# ---------------------------------------------------------------- LPs on a given matrix


def lp_parts(sf, p, A1, own_zero=None, opp_keep=None):
    """Player p's maxmin LP (as SequenceForm.lp) on P1's payoff matrix A1 (dense),
    optionally with p's sequences in own_zero held at 0 and only the opponent sequences in
    opp_keep constraining"""
    E, e, _ = sf.constraints(p)
    F, f, _ = sf.constraints(1 - p)
    Ap = csr_matrix(A1 if p == 0 else -A1.T)
    nx, nq = E.shape[1], F.shape[0]
    A_ub = hstack([-Ap.T, F.T]).tocsr()
    if opp_keep is not None:
        A_ub = A_ub[np.flatnonzero(opp_keep)]
    b_ub = np.zeros(A_ub.shape[0])
    A_eq = hstack([E, csr_matrix((E.shape[0], nq))]).tocsr()
    bounds = [(0, None)] * nx + [(None, None)] * nq
    if own_zero is not None:
        for s in np.flatnonzero(own_zero):
            bounds[s] = (0, 0)
    return A_ub, b_ub, A_eq, e, bounds, nx, f


def solve(parts, options=None):
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = parts
    c = np.concatenate([np.zeros(nx), -f])
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=options or {})
    assert r.status == 0, r.message
    return -r.fun, r.x[:nx]


def with_value(parts, value):
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = parts
    row = csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1))
    return vstack([A_ub, row]).tocsr(), np.concatenate([b_ub, [-value]]), A_eq, b_eq, bounds, nx


def ranges(parts, value, tol, seqs):
    """sharpness.py's ranges (default HiGHS options, as there), for the sequences `seqs`"""
    A_ub2, b_ub2, A_eq, b_eq, bounds, nx = with_value(parts, value - tol)
    out = np.zeros((nx, 2))
    for s in seqs:
        for j, sign in enumerate([1.0, -1.0]):
            c = np.zeros(A_ub2.shape[1])
            c[s] = sign
            r = linprog(c, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            assert r.status == 0, r.message
            out[s, j] = sign * r.fun
    return out


def distance_to_set(parts, value, target):
    """min ||x - target||_inf over the strategies guaranteeing at least `value`"""
    A_ub2, b_ub2, A_eq, b_eq, bounds, nx = with_value(parts, value)
    n = A_ub2.shape[1]
    # x - t <= target, -x - t <= -target
    I = csr_matrix((np.ones(nx), (np.arange(nx), np.arange(nx))), shape=(nx, n))
    tcol = csr_matrix(np.ones((nx, 1)))
    rows = vstack([hstack([A_ub2, csr_matrix((A_ub2.shape[0], 1))]), hstack([I, -tcol]), hstack([-I, -tcol])]).tocsr()
    b = np.concatenate([b_ub2, target, -target])
    A_eq2 = hstack([A_eq, csr_matrix((A_eq.shape[0], 1))]).tocsr()
    c = np.zeros(n + 1)
    c[-1] = 1.0
    r = linprog(c, A_ub=rows, b_ub=b, A_eq=A_eq2, b_eq=b_eq, bounds=list(bounds) + [(0, None)], method="highs",
                options=HIGHS)
    assert r.status == 0, r.message
    return r.fun


# ---------------------------------------------------------------- P1


def terminal_map(sf, tree):
    """For each terminal: its (s1, s2) sequence pair and chance reach, as SequenceForm.walk
    accumulates them"""
    rows, cols, reach = [], [], []

    def walk(i, last, r):
        kind, first, edges, infoset, value = sf.nodes[i]
        if kind == 0:
            rows.append(last[0])
            cols.append(last[1])
            reach.append(r)
        elif kind == 1:
            for e in range(first, first + edges):
                if sf.chance[e] > 0:
                    walk(sf.children[e], last, r * sf.chance[e])
        else:
            p = kind - 2
            for k, e in enumerate(range(first, first + edges)):
                nxt = list(last)
                nxt[p] = sf.seqs[p][(infoset, k)]
                walk(sf.children[e], nxt, r)

    sys.setrecursionlimit(100000)
    walk(0, [0, 0], 1.0)
    return np.array(rows), np.array(cols), np.array(reach)


def perturbation(game, tree, values):
    sf, span = game.sf, game.range
    rows, cols, reach = terminal_map(sf, tree)
    base = [lp_parts(sf, p, game.A) for p in (0, 1)]
    out = []
    for k, S in enumerate(NOISE):
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * k + seed)
            noise = rng.normal(0.0, S * span, len(rows))
            A1 = game.A.copy()
            np.add.at(A1, (rows, cols), reach * noise)
            row = {"game": game.name, "S": S, "seed": seed}
            for p in (0, 1):
                v2, x2 = solve(lp_parts(sf, p, A1), HIGHS)
                d = distance_to_set(base[p], values[p] - SLACK * span, x2)
                row[f"dist_p{p + 1}"] = d
                row[f"value_shift_p{p + 1}"] = (v2 - values[p]) / span
            out.append(row)
    return out


# ---------------------------------------------------------------- P4


def face_sharpness(game, values, support):
    sf, span = game.sf, game.range
    row = {}
    growth = []
    for p in (0, 1):
        own_zero = ~support[p]
        own_zero[0] = False
        parts = lp_parts(sf, p, game.A, own_zero=own_zero, opp_keep=support[1 - p])
        v, _ = solve(parts)
        row[f"face_value_gap_p{p + 1}"] = (v - values[p]) / span
        seqs = np.flatnonzero(support[p])
        widths = []
        for delta in DELTAS:
            r = ranges(parts, v, delta * span, seqs)
            widths.append(r[:, 1] - r[:, 0])
        row[f"face_sequences_p{p + 1}"] = len(seqs)
        row[f"face_width_p{p + 1}"] = float(widths[0].max())
        row[f"face_growth_p{p + 1}"] = float((widths[1] - widths[0]).max())
        growth.append(row[f"face_growth_p{p + 1}"])
    row["face_sharpness"] = (DELTAS[1] - DELTAS[0]) / max(max(growth), 1e-12)
    return row


# ---------------------------------------------------------------- P3, P6


def guarantee(game, p, x):
    """p's value against a best response to the plan x"""
    o = 1 - p
    return -game.tp[o].best(game.gradient(o, x))


def punishability(game, plans, cf_reach):
    """Per infoset of each player: the least punishability over the directions that leave
    the equilibrium set, and the number of free directions; plus the loss at 10 eps for the
    argmin direction (linearity check)"""
    span = game.range
    rows = []
    for p in (0, 1):
        tp = game.tp[p]
        x = plans[p]
        sigma = tp.behaviour(x)
        g0 = guarantee(game, p, x)
        for i, (parent, seqs) in enumerate(tp.infosets):
            r = x[parent]
            if r <= 1e-9:
                continue
            best, arg, free, worst = np.inf, -1, 0, 0.0
            for a in range(len(seqs)):
                d = -sigma[i].copy()
                d[a] += 1.0
                size = np.abs(d).max()
                if size <= 1e-12:
                    continue
                s2 = list(sigma)
                s2[i] = sigma[i] + EPS * d
                loss = (g0 - guarantee(game, p, tp.plan(s2))) / span
                move = EPS * r * size
                pi = loss / move
                if pi < FREE:
                    free += 1
                    if pi < 0:
                        worst = min(worst, pi)
                    continue
                if pi < best:
                    best, arg = pi, a
            row = {"player": p + 1, "infoset": tp.ids[i], "actions": len(seqs), "own_reach": r,
                   "cf_reach": cf_reach.get(tp.ids[i], np.nan), "support": int((sigma[i] > 1e-6).sum()),
                   "punish": best if arg >= 0 else np.nan, "argmin": arg, "free": free, "negative": worst}
            if arg >= 0:
                d = -sigma[i].copy()
                d[arg] += 1.0
                s2 = list(sigma)
                s2[i] = sigma[i] + 10 * EPS * d
                row["punish_10eps"] = (g0 - guarantee(game, p, tp.plan(s2))) / span / (10 * EPS * r * np.abs(d).max())
            rows.append(row)
    return rows


def punishability_lp(game, plans, support):
    """The same directions at the interior equilibrium, exactly, from supports alone. With
    (x*, y*) a strictly complementary pair (star_int for both players), the opponent's best
    responses to x* are the opponent strategies inside y*'s support, so moving x* along dx
    loses at rate max u_o(dx) . y over them (Danskin; an LP, no tolerance). The equilibrium
    set's affine hull is {E x = e, x = 0 off x*'s support, the opponent's constraints for the
    sequences in y*'s support tight} (Goldman-Tucker), so x* + eps dx is at distance
    eps dist(dx, its linear space) from the set (an LP). Per direction: `rate` over the
    L-infinity move (punish, P3 as posed) and over that distance (punish_dist, the local
    sharpness along dx). Free: distance under 1e-9 of the move, or a rate under 1e-9 of it
    (in the set to first order; free_zero_rate counts those the hull puts outside, where the
    interior supports miss part of the set)."""
    span = game.range
    sf = game.sf
    rows = []
    for p in (0, 1):
        o = 1 - p
        tp = game.tp[p]
        x = plans[p]
        sigma = tp.behaviour(x)
        F, f, _ = sf.constraints(o)
        ybounds = [(0, None) if support[o][j] else (0, 0) for j in range(F.shape[1])]
        # the linear space of the equilibrium set's affine hull, over (dx, dq)
        E, _, _ = sf.constraints(p)
        Fp, _, _ = sf.constraints(o)  # the opponent's treeplex constraints give q's rows
        A1 = game.A
        Ap = csr_matrix(A1 if p == 0 else -A1.T)
        nx, nq = E.shape[1], Fp.shape[0]
        rows_tight = (hstack([-Ap.T, Fp.T]).tocsr())[np.flatnonzero(support[o])]
        off = np.flatnonzero(~support[p])
        Z = csr_matrix((np.ones(len(off)), (np.arange(len(off)), off)), shape=(len(off), nx + nq))
        L = vstack([hstack([E, csr_matrix((E.shape[0], nq))]), Z, rows_tight]).tocsr()
        # dist LP over (w, dq, t): min t, -t <= dx - w <= t, L (w, dq) = 0
        I = csr_matrix((np.ones(nx), (np.arange(nx), np.arange(nx))), shape=(nx, nx + nq))
        tcol = csr_matrix(np.ones((nx, 1)))
        D_ub = vstack([hstack([-I, -tcol]), hstack([I, -tcol])]).tocsr()
        D_eq = hstack([L, csr_matrix((L.shape[0], 1))]).tocsr()
        cd = np.zeros(nx + nq + 1)
        cd[-1] = 1.0
        dbounds = [(None, None)] * (nx + nq) + [(0, None)]
        for i, (parent, seqs) in enumerate(tp.infosets):
            r = x[parent]
            if r <= 1e-9:
                continue
            mv = np.full(len(seqs), np.nan)
            ds = np.full(len(seqs), np.nan)
            free = zero_rate = 0
            for a in range(len(seqs)):
                d = -sigma[i].copy()
                d[a] += 1.0
                size = np.abs(d).max()
                if size <= 1e-12:
                    continue
                s2 = list(sigma)
                s2[i] = sigma[i] + d
                dx = tp.plan(s2) - x
                res = linprog(-game.gradient(o, dx), A_eq=F, b_eq=f, bounds=ybounds, method="highs", options=HIGHS)
                assert res.status == 0, res.message
                rate = -res.fun / span
                dres = linprog(cd, A_ub=D_ub, b_ub=np.concatenate([-dx, dx]), A_eq=D_eq, b_eq=np.zeros(L.shape[0]),
                               bounds=dbounds, method="highs", options=HIGHS)
                assert dres.status == 0, dres.message
                move = r * size
                if dres.fun <= 1e-9 * move or rate <= FREE * move:
                    free += 1
                    # in the set by the hull, or to first order by the rate; count where they disagree
                    zero_rate += int(dres.fun > 1e-9 * move)
                    continue
                mv[a] = rate / move
                ds[a] = rate / dres.fun
            ok = ~np.isnan(mv)
            row = {"player": p + 1, "infoset": tp.ids[i], "free": free, "free_zero_rate": zero_rate}
            if ok.any():
                am, ad = int(np.nanargmin(mv)), int(np.nanargmin(ds))
                row.update({"punish": mv[am], "argmin": am, "punish_dist": ds[ad], "argmin_dist": ad,
                            "punish_max": np.nanmax(mv)})
            else:
                row.update({"punish": np.nan, "argmin": -1, "punish_dist": np.nan, "argmin_dist": -1, "punish_max": np.nan})
            rows.append(row)
    return rows


def cf_reaches(tree, game, plans):
    sigma = t01.to_sigma(game, plans)
    _, _, others = tree.passes(sigma)
    out = {}
    for inf, hs in tree.histories.items():
        p = int(tree.player[inf])
        out[inf] = float(others[p][hs].sum())
    return out


# ---------------------------------------------------------------- per game


def measure(name):
    t0 = time.time()
    raw, tree, game = load(name)
    sf, span = game.sf, game.range
    values, star, star_int, support = [], [], [], []
    for p in (0, 1):
        v, x = sf.solve(p)
        values.append(v)
        x = t01.clean(game.tp[p], np.maximum(x, 0.0), 1e-12)
        star.append(x)
        xi, _, _ = t01.interior(sf, p, v, x, span)
        xi = t01.clean(game.tp[p], xi, 0.0)
        star_int.append(xi)
        support.append(xi > 0)
    row = {"game": name, "range": span, "value": values[0] / span,
           "nash_conv_star_int": game.nash_conv(star_int) / span}
    row.update(face_sharpness(game, values, support))
    t1 = time.time()
    pert = perturbation(game, tree, values)
    t2 = time.time()
    pd1000 = t01.pdcfr_last(game, 1000)
    row["nash_conv_pdcfr1000"] = game.nash_conv(pd1000) / span
    infos = []
    for prof, plans in (("star_int", star_int), ("pdcfr1000", pd1000)):
        cf = cf_reaches(tree, game, plans)
        exact = {}
        if prof == "star_int":  # exact rates at the equilibrium; the one-pass ones kept as *_pass
            exact = {(r["player"], r["infoset"]): r for r in punishability_lp(game, plans, support)}
        for r in punishability(game, plans, cf):
            if exact:
                for k in ("punish", "argmin", "free", "punish_10eps"):
                    r[f"{k}_pass"] = r.pop(k, np.nan)
                r.update(exact[(r["player"], r["infoset"])])
            r.update({"game": name, "profile": prof})
            infos.append(r)
    t3 = time.time()
    row.update({"seconds_face": t1 - t0, "seconds_perturb": t2 - t1, "seconds_punish": t3 - t2})
    return row, pert, infos


def run_lp(jobs, games):
    games = games or games_136()
    print(f"{len(games)} games", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        out = []
        for k, res in enumerate(pool.imap_unordered(measure, games, chunksize=1)):
            out.append(res)
            print(f"  {k + 1}/{len(games)} {res[0]['game']}", flush=True)
    suffix = "" if len(games) >= 136 else "-test"
    pd.DataFrame([r for r, _, _ in out]).sort_values("game").to_csv(RESULTS / f"t02-games{suffix}.csv", index=False)
    pd.DataFrame([x for _, p, _ in out for x in p]).to_csv(RESULTS / f"t02-perturb{suffix}.csv", index=False)
    pd.DataFrame([x for _, _, i in out for x in i]).to_csv(RESULTS / f"t02-infosets{suffix}.csv", index=False)


# ---------------------------------------------------------------- P5: Hoffman constants


def hoffman_system(game, p):
    """Player p's equilibrium set as G z <= h, C z = d over z = (x, q), payoffs over the
    range: -x_s <= 0 (s > 0), F^T q - A^T x <= 0, -q_0 <= -v; E x = e"""
    sf = game.sf
    E, e, _ = sf.constraints(p)
    F, f, _ = sf.constraints(1 - p)
    A1 = game.A / game.range
    Ap = A1 if p == 0 else -A1.T
    nx, nq = E.shape[1], F.shape[0]
    G = np.vstack([np.hstack([-np.eye(nx)[1:], np.zeros((nx - 1, nq))]),
                   np.hstack([-Ap.T, F.T.toarray()]),
                   np.concatenate([np.zeros(nx), -f]).reshape(1, -1)])
    C = np.hstack([E.toarray(), np.zeros((E.shape[0], nq))])
    return G, C


def gfun(G, C, J):
    """min ||G_J^T y + C^T u||_1 over y >= 0, sum y = 1, u free; and the minimiser y"""
    GJ = G[J]
    k, n = GJ.shape
    mc = C.shape[0]
    # variables: y (k), u (mc), s (n); min sum s; s >= +-(GJ^T y + C^T u)
    M = np.hstack([GJ.T, C.T])
    A_ub = np.vstack([np.hstack([M, -np.eye(n)]), np.hstack([-M, -np.eye(n)])])
    b_ub = np.zeros(2 * n)
    A_eq = np.concatenate([np.ones(k), np.zeros(mc + n)]).reshape(1, -1)
    c = np.concatenate([np.zeros(k + mc), np.ones(n)])
    bounds = [(0, None)] * k + [(None, None)] * mc + [(0, None)] * n
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs", options=HIGHS)
    assert r.status == 0, r.message
    return r.fun, r.x[:k]


def add_edge(trs, e):
    """Berge's step: the minimal transversals of a hypergraph with the edge e added, from
    those without it"""
    hit = [t for t in trs if t & e]
    cand = {t | {v} for t in trs if not t & e for v in e}
    cand = sorted(cand, key=len)
    keep = []
    for c in cand:
        if not any(h <= c for h in hit) and not any(k <= c for k in keep):
            keep.append(c)
    return hit + keep


def g_of(G, C, J, cache):
    if J not in cache:
        idx = sorted(J)
        cache[J] = gfun(G, C, idx) if idx else (np.inf, np.zeros(0))
    return cache[J]


def hoffman(G, C, budget_lps=20000, budget_seconds=30, max_transversals=30000, tol=1e-9, samples=100, seed=0):
    """Pena, Vera & Zuluaga's characterisation: H = 1 / min over the maximal J with
    {G_J w < 0, C w = 0} feasible of g(J). The maximal J are the complements of the minimal
    transversals of the sets that are not (each LP with g = 0 gives one: the minimiser's
    support), found by Berge's algorithm as certificates come in. Within the budget that is
    exact; past it, H is bounded below by the J found feasible so far and by `samples` sets
    J_w = {i : G_i w < 0} for random w with C w = 0 (w itself shows J_w is feasible), within
    three times the budget. Returns (H or that lower bound, exact?, LPs)"""
    m = G.shape[0]
    full = frozenset(range(m))
    cache = {}
    t0 = time.time()
    trs, exact = [frozenset()], True
    pending = list(trs)
    while pending:
        if len(cache) >= budget_lps or time.time() - t0 > budget_seconds or len(trs) > max_transversals:
            exact = False
            break
        t = pending.pop()
        J = full - t
        g, y = g_of(G, C, J, cache)
        if g <= tol:
            cert = frozenset(np.array(sorted(J))[y > 1e-9].tolist())
            trs = add_edge(trs, cert)
            pending = [u for u in trs if (full - u) not in cache]
    if exact:
        best = min(cache[full - u][0] for u in trs)
        return 1.0 / best, True, len(cache)
    rng = np.random.default_rng(seed)
    null = np.linalg.svd(C)[2][np.linalg.matrix_rank(C):].T  # a basis of {w : C w = 0}
    for _ in range(samples):
        if time.time() - t0 > 3 * budget_seconds:
            break
        w = null @ rng.normal(size=null.shape[1])
        J = frozenset(np.flatnonzero(G @ w < -1e-12 * np.abs(G @ w).max()).tolist())
        if J:
            g_of(G, C, J, cache)
    feasible = [g for g, _ in cache.values() if g > tol]
    return (1.0 / min(feasible) if feasible else np.nan), False, len(cache)


def measure_hoffman(name):
    _, _, game = load(name)
    row = {"game": name}
    for p in (0, 1):
        G, C = hoffman_system(game, p)
        t0 = time.time()
        H, exact, lps = hoffman(G, C)
        row.update({f"hoffman_p{p + 1}": H, f"exact_p{p + 1}": exact, f"lps_p{p + 1}": lps,
                    f"rows_p{p + 1}": G.shape[0], f"seconds_p{p + 1}": time.time() - t0})
    return row


def run_hoffman(jobs, games):
    s = pd.read_csv(RESULTS / "sharpness.csv")
    s["m"] = s.sequences_p1 + s.sequences_p2
    out = RESULTS / ("t02-hoffman-test.csv" if games else "t02-hoffman.csv")
    games = games or list(s[s.m <= HOFFMAN_MAX].sort_values("m").game)
    done = set(pd.read_csv(out).game) if out.exists() else set()
    todo = [g for g in games if g not in done]
    print(f"{len(games)} games, {len(todo)} to do", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, res in enumerate(pool.imap_unordered(measure_hoffman, todo, chunksize=1)):
            pd.DataFrame([res]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"  {k + 1}/{len(todo)} {res['game']} exact {res['exact_p1']},{res['exact_p2']} "
                  f"lps {res['lps_p1']},{res['lps_p2']}", flush=True)


# ---------------------------------------------------------------- P2, P6: lab runs


def run_runs(jobs):
    out = RESULTS / "t02-runs.csv"
    games = games_136()
    subprocess.run([LAB, "run", "--games", ",".join(games), "--algos", RESTART, "--est", "full", "--steps", "20000",
                    "--points", "200", "--jobs", str(jobs), "--out", str(out)], check=True,
                   creationflags=BELOW_NORMAL if os.name == "nt" else 0)


def crawlers(path, name):
    """E16's crawl test (pokesim-tabular's shrink_check) on a `lab cycle` record from T-1 to
    T+400: two-iteration means m0 (T, T+1), m1 (T+199, T+200), m2 (T+399, T+400); an infoset
    crawls if its own reach at T+400 is above 1e-3, |m2 - m1|_1 > 1e-3, at least 0.8 of
    |m1 - m0|_1, and the two moves' cosine is above 0.9. Also each infoset's median k (gainp)."""
    a = pd.read_csv(path)
    i = pd.read_csv(str(path)[:-4] + ".infosets.csv")
    rows = []
    for rule, x in a.groupby("rule"):
        t = x.step.min()  # = T
        piv = x.pivot_table(index="step", columns=["infoset", "action"], values="sigma")
        m = lambda s: 0.5 * (piv.loc[s] + piv.loc[s + 1])  # noqa: E731
        m0, m1, m2 = m(t), m(t + 199), m(t + 399)
        info = i[(i.rule == rule)]
        last = info[info.step == t + 400].set_index("infoset")
        kmed = info.groupby("infoset").k.median()
        d1, d2 = (m1 - m0), (m2 - m1)
        for inf in last.index:
            v1, v2 = d1.loc[inf].to_numpy(), d2.loc[inf].to_numpy()
            n1, n2 = np.abs(v1).sum(), np.abs(v2).sum()
            norm = np.sqrt((v1 @ v1) * (v2 @ v2))
            cos = v1 @ v2 / norm if norm > 0 else np.nan
            crawl = bool(last.loc[inf, "own_reach"] > 1e-3 and n2 > 1e-3 and n2 >= 0.8 * n1 and norm > 0 and cos > 0.9)
            rows.append({"game": name, "rule": rule, "infoset": inf, "player": int(last.loc[inf, "player"]) + 1,
                         "own_reach": last.loc[inf, "own_reach"], "cf_reach": last.loc[inf, "cf_reach"],
                         "move1": n1, "move2": n2, "cos": cos, "crawl": crawl, "k": kmed.get(inf, np.nan)})
    return rows


def one_cycle(name):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in name)
    path = SCRATCH / f"cycle-{safe}.csv"
    if not path.exists():
        subprocess.run([LAB, "cycle", "--games", name, "--algos", f"{QUARTER},pdcfr+,{GAINP}", "--steps", "999",
                        "--window", "401", "--jobs", "1", "--out", str(path)], check=True, capture_output=True,
                       creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    return crawlers(path, name)


def run_cycle(jobs):
    games = games_136()
    with Pool(jobs, initializer=lower_priority) as pool:
        out = []
        for k, rows in enumerate(pool.imap_unordered(one_cycle, games, chunksize=1)):
            out.extend(rows)
            print(f"  {k + 1}/{len(games)}", flush=True)
    pd.DataFrame(out).to_csv(RESULTS / "t02-crawl.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    names = sys.argv[3:]
    lower_priority()
    if cmd == "lp":
        run_lp(jobs, names)
    elif cmd == "hoffman":
        run_hoffman(jobs, names)
    elif cmd == "runs":
        run_runs(jobs)
    elif cmd == "cycle":
        run_cycle(jobs)
    else:
        raise SystemExit(__doc__)
