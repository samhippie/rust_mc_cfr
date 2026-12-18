"""Which notion of uniqueness decides whether the support oracle works? (E16)

    python analysis/e16_oracle.py [JOBS] [ITERATIONS]     (default 4 jobs, 20,000)
    python analysis/e16_oracle.py compare [JOBS] [ITERATIONS]
    python analysis/e16_oracle.py table

E12's oracle runs PDCFR+ on a game cut down to the actions the LP's equilibrium plays (or
ties) at the infosets its own player reaches, and scores it by NashConv in the full game: on
`duel:seed=53` it ends the plateau, on two Leduc games it never gets close. For E11's 34
stalled games of up to 337 sequences (results/e12-resist.csv), this sets the oracle's outcome
against three notions of uniqueness, all from the sequence-form LP (analysis/equilibria.py):

on-path   each player's realisation plan is the same in every equilibrium at the infosets
          its own play reaches and the other player's equilibrium play (the LP's) reaches
          too (what E9 checked)
plan      the same at every sequence, the infosets the other player doesn't reach included
          (E12's `unique`: false for 33 of the 34)
cut       the cut-down game has no equilibrium strategy the full game lacks: each kept
          sequence's least and greatest probability over the cut-down game's equilibrium
          strategies (its LP: the full game's with the removed sequences held at 0 and the
          other player's removed sequences' constraints dropped) equals its range over the
          full game's

Taking out only actions that do strictly worse can't add equilibria where the equilibrium is
unique (their constraints don't bind there), so `plan` implies `cut`. Ranges are a bounding
box, so a wider range shows the cut adds equilibria but equal ranges don't show it adds none.
Writes results/e16-oracle.csv (cached by game).

compare  PDCFR+ on each game and on its cut-down game for ITERATIONS: the run on the game's
         NashConv, and the cut-down run's in the full game and in the cut-down game (best
         responses with the kept actions only). A cut-down run that converges in its own game
         but not in the full one has found an equilibrium the full game lacks. Writes
         results/e16-oracle-compare.csv (cached by game).
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e12_cycle  # noqa: E402
import e12_resist as er  # noqa: E402
import equilibria  # noqa: E402
import prototype as pt  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "e16-oracle.csv"
WIDE = 1e-6


def removed_sequences(sf, tp, masks):
    """Per player, the sequences the cut takes out: the masked actions and everything below"""
    out = []
    for p in (0, 1):
        gone = set()
        # Treeplex order puts parents before children
        for inf, mask in zip(tp[p].ids, masks[p]):
            parent = sf.parent[p][inf]
            for k in range(sf.actions[inf]):
                s = sf.seqs[p][(inf, k)]
                if parent in gone or (mask is not None and not mask[k]):
                    gone.add(s)
        out.append(gone)
    return out


def cut_lp(sf, p, gone):
    """Player p's maxmin LP on the cut-down game, in the full game's variables"""
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = sf.lp(p)
    bounds = list(bounds)
    for s in gone[p]:
        bounds[s] = (0, 0)
    # the other player's removed sequences: their constraints go, and the duals of the
    # infosets below them are held at 0
    other = 1 - p
    keep = [s for s in range(A_ub.shape[0]) if s not in gone[other]]
    A_ub, b_ub = A_ub[keep], b_ub[keep]
    _, _, infosets = sf.constraints(other)
    for row, inf in enumerate(infosets, start=1):
        if sf.parent[other][inf] in gone[other]:
            bounds[nx + row] = (0, 0)
    return A_ub, b_ub, A_eq, b_eq, bounds, nx, f


def solve_ranges(lp, value=None):
    """The LP's value and each of p's sequences' least and greatest probability over its
    optimal set (with the value held to within equilibria.TOL)"""
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = lp
    c = np.concatenate([np.zeros(nx), -f])
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    best = -r.fun
    hold = best if value is None else value
    row = csr_matrix(c.reshape(1, -1))
    A2 = vstack([A_ub, row]).tocsr()
    b2 = np.concatenate([b_ub, [-(hold - equilibria.TOL)]])
    out = np.zeros((nx, 2))
    for s in range(nx):
        for j, sign in enumerate([1.0, -1.0]):
            cs = np.zeros(A2.shape[1])
            cs[s] = sign
            q = linprog(cs, A_ub=A2, b_ub=b2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            assert q.status == 0, q.message
            out[s, j] = sign * q.fun
    return best, out


def opponent_unreached(g):
    """Per player, per infoset (Treeplex order): whether the LP equilibrium's other player
    (with chance) leaves every action's counterfactual value at 0, as er.unreached_play"""
    plans = g.solution()
    out = []
    for p in (0, 1):
        tp = g.tp[p]
        sigma = tp.behaviour(plans[p])
        u = g.gradient(p, plans[1 - p]).copy()
        flags = [False] * len(tp.infosets)
        for i in range(len(tp.infosets) - 1, -1, -1):
            parent, seqs = tp.infosets[i]
            q = u[seqs].copy()
            flags[i] = np.abs(q).max() <= 1e-12 * g.range
            u[parent] += sigma[i] @ q
        out.append(flags)
    return out


def study(args):
    name, iterations = args
    e12_cycle.lower_priority()
    t0 = time.time()
    g = pt.Game(name)
    sf, tp = g.sf, g.tp
    masks = er.equilibrium_masks(g)
    gone = removed_sequences(sf, tp, masks)
    unreached = opponent_unreached(g)
    row = dict(game=name, sequences=max(t.n for t in tp), cut=sum(len(x) for x in gone))
    on_path_unique, plan_unique, cut_same = True, True, True
    widest_on, widest_threat, widest_cut = 0.0, 0.0, 0.0
    for p in (0, 1):
        value, full = solve_ranges(sf.lp(p))
        cut_value, cut = solve_ranges(cut_lp(sf, p, gone))
        row[f"value_gap_p{p + 1}"] = cut_value - value
        width = full[:, 1] - full[:, 0]
        plan_unique &= bool((width <= WIDE).all())
        for i, (parent, seqs) in enumerate(tp[p].infosets):
            if full[parent, 1] <= 1e-9:
                continue  # own play never reaches it
            w = width[seqs].max()
            if unreached[p][i]:
                widest_threat = max(widest_threat, w)
            else:
                widest_on = max(widest_on, w)
                on_path_unique &= bool(w <= WIDE)
        kept = np.array([s for s in range(len(full)) if s not in gone[p]])
        extra = np.maximum(full[kept, 0] - cut[kept, 0], cut[kept, 1] - full[kept, 1]).max()
        widest_cut = max(widest_cut, extra)
        cut_same &= bool(extra <= WIDE)
    row.update(on_path_unique=on_path_unique, plan_unique=plan_unique, cut_same=cut_same,
               widest_on_path=widest_on, widest_threat=widest_threat, widest_cut_extra=widest_cut,
               lp_seconds=time.time() - t0)
    # the oracle: PDCFR+ on the cut-down game, scored in the full game
    t1 = time.time()
    run = er.Restricted(g, pt.Rule(alpha=2.3), masks)
    best, at = np.inf, iterations
    for t in range(1, iterations + 1):
        run.step()
        if t % 50 == 0 or t == iterations or t < 50:
            nc = min(g.nash_conv(run.plans), g.nash_conv(run.average())) / g.range
            best = min(best, nc)
            if best <= 1e-13:
                at = t
                break
    row.update(oracle_best=best, oracle_iterations=at, oracle_solved=bool(best <= 1e-13), oracle_seconds=time.time() - t1)
    return row


def restricted_nash_conv(g, masks, plans):
    """NashConv in the cut-down game: best responses that use only the kept actions"""
    total = 0.0
    for p in (0, 1):
        u = g.gradient(p, plans[1 - p]).copy()
        tp = g.tp[p]
        for i in range(len(tp.infosets) - 1, -1, -1):
            parent, seqs = tp.infosets[i]
            vals, m = u[seqs], masks[p][i]
            u[parent] += (vals[m] if m is not None else vals).max()
        total += u[0]
    return total


def compare(args):
    """PDCFR+ on the game and on the cut-down game, ITERATIONS each: the least NashConv
    (of the last iterate or the average, over the range, every 50 iterations) of the run on
    the game, and of the cut-down run in the full game and in the cut-down game"""
    name, iterations = args
    e12_cycle.lower_priority()
    g = pt.Game(name)
    masks = er.equilibrium_masks(g)
    cut, full = er.Restricted(g, pt.Rule(alpha=2.3), masks), pt.Run(g, pt.Rule(alpha=2.3))
    best = dict(uncut=np.inf, cut_full=np.inf, cut_cut=np.inf)
    for t in range(1, iterations + 1):
        cut.step()
        full.step()
        if t % 50 == 0 or t == iterations:
            best["uncut"] = min(best["uncut"], g.nash_conv(full.plans), g.nash_conv(full.average()))
            best["cut_full"] = min(best["cut_full"], g.nash_conv(cut.plans), g.nash_conv(cut.average()))
            best["cut_cut"] = min(best["cut_cut"], restricted_nash_conv(g, masks, cut.plans), restricted_nash_conv(g, masks, cut.average()))
    return dict(game=name, iterations=iterations, **{k: v / g.range for k, v in best.items()})


def compare_all(jobs, iterations):
    out = RESULTS / "e16-oracle-compare.csv"
    games = list(pd.read_csv(RESULTS / "e12-resist.csv").sort_values("sequences").game)
    done = set(pd.read_csv(out).game) if out.exists() else set()
    with Pool(jobs) as pool:
        for row in pool.imap_unordered(compare, [(g, iterations) for g in games if g not in done]):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"{row['game']}: uncut {row['uncut']:.1e}; cut {row['cut_full']:.1e} in the full game, {row['cut_cut']:.1e} in the cut-down one", flush=True)


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    games = list(pd.read_csv(RESULTS / "e12-resist.csv").sort_values("sequences").game)
    done = set(pd.read_csv(OUT).game) if OUT.exists() else set()
    todo = [(g, iterations) for g in games if g not in done]
    with Pool(jobs) as pool:
        for row in pool.imap_unordered(study, todo):
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(f"{row['game']}: on-path unique {row['on_path_unique']}, plan unique {row['plan_unique']}, "
                  f"cut keeps the set {row['cut_same']} (widest extra {row['widest_cut_extra']:.1e}); "
                  f"oracle {row['oracle_best']:.1e} at {row['oracle_iterations']}", flush=True)
    table()


def table():
    d = pd.read_csv(OUT)
    print(f"\n{len(d)} games; oracle solved (1e-13 of the range in the full game) on {int(d.oracle_solved.sum())}")
    for col in ("on_path_unique", "plan_unique", "cut_same"):
        print(f"\n{col}:")
        print(pd.crosstab(d[col], d.oracle_solved, rownames=[col], colnames=["oracle solved"]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        table()
    elif len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare_all(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 20000)
    else:
        main()
