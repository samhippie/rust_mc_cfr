"""Topic 04 follow-ups: the clairvoyance gap G at several equilibria, where the opponent
changes when the state is revealed, and the loss of determinized play

    python experiments/f04_reveal.py vertices [JOBS]       follow-up 1 (extension): G at random
                                                           vertices of the opponent's equilibrium set
    python experiments/f04_reveal.py change [JOBS]         follow-up 2: where the opponent changes
    python experiments/f04_reveal.py determinized [JOBS]   follow-up 3: determinized play's loss

All on the 136 LP games (results/sharpness.csv), JOBS processes (default 6) at below-normal
priority. Reuses experiments/t04_reveal.py (exports, `Original`: the LP vertex `star`, the
interior equilibrium `star_int`, cfr100, pdcfr100) and its `refine:PLAYER:WHEN:all` trees.
Values are over the game's payoff range. Player p is the one shown the state, o the other.

vertices -> results/f04-vertices.csv, one row per (game, p, WHEN in {0, e1}):
  G at K = 8 vertices of o's equilibrium set (each the LP minimum of a random linear
  objective over o's plans, seeded from zlib.crc32 of the game and player), G at their mean,
  and G at plain CFR's average after 1000 iterations (cfr1000) and pdcfr+'s last iterate
  after 1000 (pdcfr1000). G(y) = BR_p(Gamma_S, y) - BR_p(Gamma, y), as in t04_reveal.

change -> results/f04-change.csv, one row per (game, p, WHEN in {0, e1}, variant) where p
  makes at least two decisions on some path, and results/f04-change-infosets.csv (per o
  infoset, the closest pair's change):
  o's equilibrium in the refined game Gamma_S closest to its equilibrium in Gamma. The change
  at o's infoset J is local: c_J = sum_a |y_new(J,a) - sigma_old(a|J) y_new(par J)|, i.e. o's
  own reach of J in the new plan times the L1 change of J's behaviour (linear in y_new for a
  fixed sigma_old). An infoset that no old equilibrium plan in hand reaches is free (its old
  behaviour is arbitrary). Variants:
  - `pair`: alternate (y_new given sigma_old: LP over o's equilibrium set in Gamma_S; then
    y_old given sigma_new: LP over o's equilibrium set in Gamma, with old-reach weights),
    starting from sigma_old = star_int, up to 8 rounds; the best y_new step is kept;
  - `int`, `vertex`: one y_new step against sigma_old = star_int, or the LP vertex star.
  Weights: `own` (c_J as is) and `chance` (c_J times J's reach by chance and a uniform p).
  Each o history is "after" when a p decision above it on the path is at a shown infoset,
  i.e. a refined infoset with fewer histories than the original (p has been told something
  there); J's change is split by the chance x uniform-p weight of its histories.

determinized -> results/f04-determinized.csv, one row per (game, p, variant):
  every node's perfect-information value (both players see everything from there on:
  backward induction, max/min at decisions, expectation at chance); at each of p's infosets
  the actions with the best belief-weighted perfect-information value, beliefs from chance and
  o's equilibrium strategy (chance and uniform o where o's strategy never reaches the infoset);
  p plays them uniformly (`uniform`, ties within TIE of the range) or the first of them
  (`first`). Loss against o's equilibrium strategy: v_p - u_p(det, sigma*_o); against a best
  responder: v_p - min_y u_p(det, y). Beliefs and the fixed opponent from star_int (primary)
  or star.
"""

import ctypes
import importlib.util
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("t04_experiment", ROOT / "experiments" / "t04_reveal.py")
t04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t04)
t01 = t04.t01
equilibria = t04.equilibria
prototype = t04.prototype

RESULTS = ROOT / "results"
SLACK = t04.SLACK
HIGHS = t04.HIGHS
K_VERTICES = 8
ROUNDS = 8
TIE = 1e-7          # of the range: determinized actions this close to the best tie
REACH = 1e-12       # an infoset a plan reaches above this


def lower_priority():
    """topic 05's: below-normal priority for this process"""
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def games():
    return sorted(pd.read_csv(RESULTS / "sharpness.csv").game)


# ---------------------------------------------------------------- refined games


class Refined:
    """p's refinement `refine:p+1:WHEN:all` of an Original g, with o's sequences mapped to the
    original numbering and the shown (split) p nodes"""

    def __init__(self, g, p, when, what="all"):
        self.p, self.o, self.when = p, 1 - p, str(when)
        raw = t04.export(f"{g.name}+refine:{p + 1}:{when}:{what}")
        nodes = raw[0]
        assert len(nodes) == len(g.raw[0])
        inf_map = {}
        for (kind, _, _, inf, _), (kind0, _, _, inf0, _) in zip(nodes, g.raw[0]):
            assert kind == kind0
            if kind >= 2:
                inf_map.setdefault(inf, inf0)
        self.sf = equilibria.SequenceForm(*raw)
        o = self.o
        sf = g.game.sf
        n_or, n_o = len(self.sf.seqs[o]), len(sf.seqs[o])
        cols = np.zeros(n_or, dtype=np.int64)
        for key, s in self.sf.seqs[o].items():
            cols[s] = 0 if key is None else sf.seqs[o][(inf_map[key[0]], key[1])]
        self.P = csr_matrix((np.ones(n_or), (np.arange(n_or), cols)), shape=(n_or, n_o))
        self.identity = bool(n_or == n_o and (cols == np.arange(n_o)).all())
        self.seqs = len(self.sf.seqs[p])
        self.tp = prototype.Treeplex(self.sf, p)
        self.A = self.sf.matrix(p)
        # shown nodes: p's refined infoset has fewer histories than the original
        ref = np.array([x[3] for x in nodes])
        orig = g.tree.infoset
        kind = g.tree.kind
        mine = kind == 2 + p
        cnt_r = pd.Series(ref[mine]).value_counts()
        cnt_o = pd.Series(orig[mine]).value_counts()
        split = np.zeros(g.tree.n, dtype=bool)
        idx = np.nonzero(mine)[0]
        split[idx] = cnt_r.loc[ref[idx]].values < cnt_o.loc[orig[idx]].values
        self.split_nodes = int(split.sum())
        after = np.zeros(g.tree.n, dtype=bool)
        t = g.tree
        for i in range(t.n):  # children come after their parents
            k = t.edges[i]
            if k:
                ch = t.children[t.first[i]:t.first[i] + k]
                after[ch] = after[i] or split[i]
        self.after = after
        self._values = None

    def values(self):
        if self._values is None:
            self._values = (self.sf.solve(self.p)[0], self.sf.solve(self.o)[0])
        return self._values

    def G(self, g, y):
        """(BR_p(Gamma_S, y) - BR_p(Gamma, y)) / range for o's plan y (original numbering)"""
        return (self.tp.best(self.A @ (self.P @ y)) - g.br(self.p, y)) / g.span


# ---------------------------------------------------------------- o's equilibrium sets as LP rows


def eq_rows(F, f, M, v, span, E_o, e_o):
    """Rows over [y, q] for o's plans y guaranteeing v - SLACK*range: F^T q <= M y (M: o's
    payoff per p sequence), f^T q >= v - slack, E_o y = e_o"""
    n_y = E_o.shape[1]
    A_ub = vstack([hstack([-M, F.T]), hstack([csr_matrix((1, n_y)), csr_matrix(-f.reshape(1, -1))])]).tocsr()
    b_ub = np.concatenate([np.zeros(M.shape[0]), [-(v - SLACK * span)]])
    A_eq = hstack([E_o, csr_matrix((E_o.shape[0], F.shape[0]))]).tocsr()
    return A_ub, b_ub, A_eq, e_o.copy(), F.shape[0]


def original_set(g, o):
    p = 1 - o
    sf = g.game.sf
    E_o, e_o, _ = sf.constraints(o)
    F, f, _ = sf.constraints(p)
    return eq_rows(F, f, sf.matrix(o).T, g.values[o], g.span, E_o, e_o)


def refined_set(g, r):
    o, p = r.o, r.p
    E_o, e_o, _ = g.game.sf.constraints(o)
    F, f, _ = r.sf.constraints(p)
    M = (r.sf.matrix(o).T @ r.P).tocsr()
    return eq_rows(F, f, M, r.values()[1], g.span, E_o, e_o)


def solve_in(rows, c_y, extra=None):
    """min c_y^T y (+ extra aux objective) over the set; extra = (rows over [y, t], b, cost
    over t) adds aux variables t >= 0. Returns y and t."""
    A_ub, b_ub, A_eq, b_eq, n_q = rows
    n_y = A_eq.shape[1] - n_q
    if extra is None:
        c = np.concatenate([c_y, np.zeros(n_q)])
        bounds = [(0, None)] * n_y + [(None, None)] * n_q
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=HIGHS)
        assert r.status == 0, r.message
        return r.x[:n_y], None
    X, xb, cost = extra
    n_t = len(cost)
    # X is over [y, t]; put q's columns in between
    Xy, Xt = X[:, :n_y], X[:, n_y:]
    big = vstack([hstack([A_ub, csr_matrix((A_ub.shape[0], n_t))]),
                  hstack([Xy, csr_matrix((X.shape[0], n_q)), Xt])]).tocsr()
    b = np.concatenate([b_ub, xb])
    A_eq2 = hstack([A_eq, csr_matrix((A_eq.shape[0], n_t))]).tocsr()
    c = np.concatenate([c_y, np.zeros(n_q), cost])
    bounds = [(0, None)] * n_y + [(None, None)] * n_q + [(0, None)] * n_t
    r = linprog(c, A_ub=big, b_ub=b, A_eq=A_eq2, b_eq=b_eq, bounds=bounds, method="highs", options=HIGHS)
    assert r.status == 0, r.message
    return r.x[:n_y], r.x[n_y + n_q:]


# ---------------------------------------------------------------- follow-up 1: vertices


def vertices(name):
    t0 = time.time()
    try:
        g = t04.Original(name)
    except Exception as e:  # noqa: BLE001
        return [{"game": name, "error": repr(e)[:300]}]
    extra = {"cfr1000": t01.cfr_averages(g.game, {1000})[1000], "pdcfr1000": t01.pdcfr_last(g.game, 1000)}
    rows = []
    for p in (0, 1):
        o = 1 - p
        rows_o = original_set(g, o)
        rng = np.random.default_rng(zlib.crc32(f"{name}|{p}".encode()))
        ys = []
        for _ in range(K_VERTICES):
            y, _ = solve_in(rows_o, rng.standard_normal(len(g.game.sf.seqs[o])))
            ys.append(t01.clean(g.game.tp[o], np.maximum(y, 0.0), 1e-12))
        mean = np.mean(ys, axis=0)
        whens = ["0"] + (["e1"] if g.depths[p] >= 2 else [])
        for when in whens:
            try:
                r = Refined(g, p, when)
            except Exception as e:  # noqa: BLE001
                rows.append({"game": name, "player": p + 1, "when": when, "error": repr(e)[:300]})
                continue
            row = {"game": name, "player": p + 1, "when": when, "depth": g.depths[p], "seqs_refined": r.seqs}
            if r.seqs > t04.MAX_SEQS:
                row["skipped"] = True
                rows.append(row)
                continue
            for k, y in enumerate(ys):
                row[f"G_v{k}"] = r.G(g, y)
                # how far each vertex is from o's guarantee in Gamma (a check: <= SLACK)
                row[f"gap_v{k}"] = (g.br(p, y) - g.values[p]) / g.span
            row["G_vmean"] = r.G(g, mean)
            row["distinct_vertices"] = len({tuple(np.round(y, 9)) for y in ys})  # at 1e-9: counts wiggles within the slack too
            for prof, plans in {**g.profiles, **extra}.items():
                row[f"G_{prof}"] = r.G(g, plans[o])
                row[f"nc_{prof}"] = g.game.nash_conv(plans) / g.span
            rows.append(row)
    for row in rows:
        row["seconds"] = time.time() - t0
    return rows


# ---------------------------------------------------------------- follow-up 2: where o changes


def change_rows(tp, sigma, free, weight):
    """Rows over [y, t] for t_s >= |y_s - sigma(s) y_parent(s)| at the non-free infosets, and
    the cost of t (weight of the infoset); one t per non-empty sequence"""
    n = tp.n
    r_i, c_i, v_i = [], [], []
    cost = np.zeros(n - 1)
    for k, ((parent, seqs), s) in enumerate(zip(tp.infosets, sigma)):
        if free[k]:
            continue
        for a, sq in enumerate(seqs):
            r_i += [sq - 1, sq - 1]
            c_i += [sq, parent]
            v_i += [1.0, -s[a]]
            cost[sq - 1] = weight[k]
    D = csr_matrix((v_i, (r_i, c_i)), shape=(n - 1, n))
    I = identity(n - 1, format="csr")
    X = vstack([hstack([D, -I]), hstack([-D, -I])]).tocsr()
    return X, np.zeros(2 * (n - 1)), cost


def local_change(tp, y_new, sigma_old, free):
    """c_J per infoset (tp order)"""
    out = np.zeros(len(tp.infosets))
    for k, ((parent, seqs), s) in enumerate(zip(tp.infosets, sigma_old)):
        if not free[k]:
            out[k] = np.abs(y_new[seqs] - s * y_new[parent]).sum()
    return out


def reached(tp, y):
    return np.array([y[parent] > REACH for parent, _ in tp.infosets])


def closest(tp, rows_new, rows_old, y_start, weight, rounds):
    """Alternate between o's equilibrium sets in Gamma_S (new) and Gamma (old) from y_start
    (old); returns (y_old, y_new, c_J per infoset) of the best new step, and the rounds' objectives"""
    y_old = y_start
    best, objs = None, []
    for _ in range(rounds):
        sig_old, free_old = tp.behaviour(y_old), ~reached(tp, y_old)
        X, xb, cost = change_rows(tp, sig_old, free_old, weight)
        y_new, _ = solve_in(rows_new, np.zeros(tp.n), (X, xb, cost))
        y_new = t01.clean(tp, np.maximum(y_new, 0.0), 1e-12)
        c = local_change(tp, y_new, sig_old, free_old)
        obj = float((weight * c).sum())
        objs.append(obj)
        if best is None or obj < best[3] - 1e-12:
            best = (y_old, y_new, c, obj)
        elif len(objs) >= 2 and abs(objs[-1] - objs[-2]) <= 1e-10 * max(1.0, abs(obj)):
            break
        if rows_old is None:
            break
        sig_new, free_new = tp.behaviour(y_new), ~reached(tp, y_new)
        X, xb, cost = change_rows(tp, sig_new, free_new, weight)
        y_old, _ = solve_in(rows_old, np.zeros(tp.n), (X, xb, cost))
        y_old = t01.clean(tp, np.maximum(y_old, 0.0), 1e-12)
    return best[0], best[1], best[2], objs, best[3]


def change(name):
    t0 = time.time()
    try:
        g = t04.Original(name, rough=False)
    except Exception as e:  # noqa: BLE001
        return [{"game": name, "error": repr(e)[:300]}], []
    t = g.tree
    # each node's reach by chance and a uniform player: others[o] is chance x uniform p
    _, _, others_uniform = t.passes({})
    rows, inf_rows = [], []
    for p in (0, 1):
        if g.depths[p] < 2:
            continue
        o = 1 - p
        tp = g.game.tp[o]
        rows_old = original_set(g, o)
        for when in ("0", "e1"):
            try:
                r = Refined(g, p, when)
            except Exception as e:  # noqa: BLE001
                rows.append({"game": name, "player": p + 1, "when": when, "error": repr(e)[:300]})
                continue
            base = {"game": name, "player": p + 1, "when": when, "depth": g.depths[p], "seqs_refined": r.seqs,
                    "split_nodes": r.split_nodes}
            if r.seqs > t04.MAX_SEQS:
                rows.append({**base, "skipped": True})
                continue
            rows_new = refined_set(g, r)
            v_p_r = r.values()[0]
            # per o infoset: the chance x uniform-p weight and its share after a shown p decision
            w_hist = others_uniform[o]
            cw, after_share = np.zeros(len(tp.ids)), np.zeros(len(tp.ids))
            for k, inf in enumerate(tp.ids):
                hs = t.histories[inf]
                w = w_hist[hs]
                cw[k] = w.sum()
                after_share[k] = (w * r.after[hs]).sum() / w.sum() if w.sum() > 0 else float(r.after[hs].mean())
            for wname, weight in (("own", np.ones(len(tp.ids))), ("chance", cw)):
                for variant, start, rounds, other in (("pair", g.star_int[o], ROUNDS, rows_old),
                                                      ("int", g.star_int[o], 1, None),
                                                      ("vertex", g.star[o], 1, None)):
                    y_old, y_new, c, objs, obj = closest(tp, rows_new, other, start, weight, rounds)
                    wc = weight * c
                    total = wc.sum()
                    row = dict(base, weights=wname, variant=variant, rounds=len(objs), objective=obj,
                               objective_first=objs[0], total=total,
                               before=float((wc * (1 - after_share)).sum()), after=float((wc * after_share).sum()),
                               infosets_o=len(tp.ids), infosets_after=int((after_share >= 1 - 1e-12).sum()),
                               infosets_mixed=int(((after_share > 1e-12) & (after_share < 1 - 1e-12)).sum()),
                               infosets_changed=int((c > 1e-6).sum()),
                               # the opportunity: o's (weighted) reach of infosets before/after
                               reach_before=float((weight * np.array([y_old[pa] for pa, _ in tp.infosets]) * (1 - after_share)).sum()),
                               reach_after=float((weight * np.array([y_old[pa] for pa, _ in tp.infosets]) * after_share).sum()),
                               # checks: y_new optimal in Gamma_S, y_old optimal in Gamma
                               check_new=(r.tp.best(r.A @ (r.P @ y_new)) - v_p_r) / g.span,
                               check_old=(g.br(p, y_old) - g.values[p]) / g.span,
                               G_old=r.G(g, y_old))
                    rows.append(row)
                    if variant == "pair" and wname == "own":
                        for k, inf in enumerate(tp.ids):
                            if c[k] > 1e-9 or after_share[k] > 0:
                                inf_rows.append({"game": name, "player": p + 1, "when": when, "o_infoset": inf,
                                                 "change": c[k], "after_share": after_share[k], "chance_w": cw[k],
                                                 "reach_old": y_old[tp.infosets[k][0]],
                                                 "reach_new": y_new[tp.infosets[k][0]]})
    for row in rows:
        row["seconds"] = time.time() - t0
    return rows, inf_rows


# ---------------------------------------------------------------- follow-up 3: determinized play


def pi_values(t):
    """P1's perfect-information value at every node"""
    V = np.where(t.kind == 0, t.value, 0.0)
    V[t.kind == 2] = -np.inf
    V[t.kind == 3] = np.inf
    pk = t.kind[t.eparent]
    for lv in reversed(t.levels):
        par, ch, k = t.eparent[lv], t.children[lv], pk[lv]
        c = k == 1
        np.add.at(V, par[c], t.chance[lv][c] * V[ch[c]])
        m = k == 2
        np.maximum.at(V, par[m], V[ch[m]])
        m = k == 3
        np.minimum.at(V, par[m], V[ch[m]])
    return V


def determinized(name):
    t0 = time.time()
    try:
        g = t04.Original(name, rough=False)
    except Exception as e:  # noqa: BLE001
        return [{"game": name, "error": repr(e)[:300]}]
    t, game, span = g.tree, g.game, g.span
    V = pi_values(t)
    _, _, others_uniform = t.passes({})
    rows = []
    for prof in ("star_int", "star"):
        sigma = t01.to_sigma(game, g.profiles[prof])
        _, _, others = t.passes(sigma)
        for p in (0, 1):
            o = 1 - p
            sign = 1.0 if p == 0 else -1.0
            tp = game.tp[p]
            scores, fallback = [], 0
            for inf in tp.ids:
                hs = t.histories[inf]
                w = others[p][hs]
                if w.sum() <= 0:
                    w = others_uniform[p][hs]
                    fallback += 1
                b = w / w.sum()
                scores.append(b @ (sign * V[t.child_matrix[inf]]))
            y = g.profiles[prof][o]
            A_p, A_o = g.A[p], g.A[o]
            for tie, tie_label in ((TIE, "uniform"), (1e-9, "uniform_1e-9"), (1e-5, "uniform_1e-5"), (TIE, "first")):
                beh = []
                for s in scores:
                    best = s >= s.max() - tie * span
                    if tie_label == "first":
                        v = np.zeros(len(s))
                        v[np.argmax(best)] = 1.0
                    else:
                        v = best / best.sum()
                    beh.append(v)
                x = tp.plan(beh)
                u_fixed = float(x @ (A_p @ y))
                br_o = game.tp[o].best(A_o @ x)
                rows.append({"game": name, "player": p + 1, "profile": prof, "ties": tie_label,
                             "loss_fixed": (g.values[p] - u_fixed) / span,
                             "loss_br": (g.values[p] + br_o) / span,
                             "infosets": len(tp.ids), "fallback_infosets": fallback,
                             "mixed_infosets": int(sum((v > 0).sum() > 1 for v in beh)),
                             "value": g.values[p] / span, "seconds": time.time() - t0})
    return rows


# ---------------------------------------------------------------- driver


def pool_map(fn, items, jobs):
    with Pool(jobs, initializer=lower_priority) as pool:
        out = []
        for k, res in enumerate(pool.imap_unordered(fn, items, chunksize=1)):
            out.append(res)
            if (k + 1) % 10 == 0 or k + 1 == len(items):
                print(f"{k + 1}/{len(items)}", flush=True)
    return out


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    names = sys.argv[3:] or games()
    lower_priority()
    t0 = time.time()
    if what == "vertices":
        out = pool_map(vertices, names, jobs)
        pd.DataFrame([r for rows in out for r in rows]).to_csv(RESULTS / "f04-vertices.csv", index=False)
    elif what == "change":
        out = pool_map(change, names, jobs)
        pd.DataFrame([r for rows, _ in out for r in rows]).to_csv(RESULTS / "f04-change.csv", index=False)
        pd.DataFrame([r for _, inf in out for r in inf]).to_csv(RESULTS / "f04-change-infosets.csv", index=False)
    elif what == "determinized":
        out = pool_map(determinized, names, jobs)
        pd.DataFrame([r for rows in out for r in rows]).to_csv(RESULTS / "f04-determinized.csv", index=False)
    else:
        raise SystemExit(__doc__)
    print(f"done in {time.time() - t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()
