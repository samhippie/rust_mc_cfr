"""Topic 06's follow-up 4: why the six "mixed" games with a pure equilibrium don't lock in

    python experiments/f06_pure.py six [JOBS]       writes results/f06-pure.csv and f06-pure-seqs.csv
    python experiments/f06_pure.py control [JOBS]   the same for the degenerate games with at most
                                                   200 sequences a player (62 of the 84), as a
                                                   control: results/f06-pure-control.csv

The six: the games of the 136 where topic 06's local search found a pure profile inside an LP
equilibrium's supports with relative NashConv below 1e-9 (results/t06-traits.csv, `pure_nc`).
Per game:
  the pure point   topic 06's search (experiments/t06_mixing.py `best_pure`), started from the LP
                   vertex and from the relative-interior equilibrium, here returning the profile;
                   the first start that reaches relative NashConv below 1e-9 gives the point
  isolation        each sequence's least and greatest probability over the player's equilibrium
                   set (analysis/equilibria.py `ranges`, the value held to within 1e-9 x range,
                   HiGHS feasibility tolerances 1e-10 as topic 03's); a sequence is free if its
                   range is wider than 1e-6. The affine rank of the 2n range LPs' solutions is a
                   lower bound on the dimension of the player's equilibrium set (singular values
                   above 1e-5; the value slack alone moves strict games' sequences by up to 4e-7).
                   The pure point is isolated only if both players' sets are single points.
  gaps             topic 03's measures at the pure point (experiments/t03_neartie.py
                   `point_measures`): at infosets the point reaches by its own play, each unplayed
                   action's counterfactual gap over the payoff range (best response below unplayed
                   actions); exact ties are gaps at or below 1e-11 (topic 03's TIE). Split by the
                   infoset's opponent-and-chance reach at the point (above 1e-9, or nil).
  dynamics         plain CFR (topic 03's engine: alternating regret matching, as `lab run`'s
                   `cfr`) for 5,000 iterations: the last iterate's relative NashConv, its L1
                   distance to the nearest equilibrium (topic 03's `nearest_equilibrium`, summed
                   over players) and to the pure point; `pdcfr+`'s and plain CFR's recorded
                   last iterates at 5,000 from results/t06-full.csv for comparison.
"""

import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t03 = _load("t03_driver", ROOT / "experiments" / "t03_neartie.py")
t06 = _load("t06_driver", ROOT / "experiments" / "t06_mixing.py")
t01 = t06.t01
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f06/lab-96252da.exe"
t03.LAB = t06.LAB = t01.LAB = LAB
t03.equilibria.LAB = LAB
WIDE = 1e-6
VALUE_TOL = 1e-9
CFR_STEPS = 5000


def six():
    tr = pd.read_csv(RESULTS / "t06-traits.csv")
    tr = tr[tr.profile.isin(["star", "star_int"])]
    return sorted(tr[tr.pure_nc < 1e-9].game.unique())


def pure_point(game, plans, span, budget=4000):
    """t06_mixing.best_pure, returning the pure plans it ends on"""
    tp = game.tp
    beh = [tp[p].behaviour(plans[p]) for p in (0, 1)]
    supp = [[np.flatnonzero(b > t06.STRICT) if (b > t06.STRICT).any() else np.array([int(np.argmax(b))]) for b in beh[p]]
            for p in (0, 1)]
    choice = [[int(np.argmax(b)) for b in beh[p]] for p in (0, 1)]

    def pl():
        return [tp[p].plan([np.eye(len(b))[c] for b, c in zip(beh[p], choice[p])]) for p in (0, 1)]

    def nc():
        return game.nash_conv(pl()) / span

    best = nc()
    evals = 1
    for _ in range(4):
        improved = False
        for p in (0, 1):
            for i, s in enumerate(supp[p]):
                if len(s) < 2:
                    continue
                keep = choice[p][i]
                for a in s:
                    if a == keep or evals >= budget:
                        continue
                    choice[p][i] = int(a)
                    v = nc()
                    evals += 1
                    if v < best - 1e-15:
                        best, keep, improved = v, int(a), True
                choice[p][i] = keep
        if not improved or evals >= budget:
            break
    return best, pl()


def ranges(sf, p, value, span):
    """analysis/equilibria.py's ranges with tight HiGHS tolerances; also each LP's solution"""
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = sf.lp(p)
    row = csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1))
    A_ub2 = vstack([A_ub, row]).tocsr()
    b_ub2 = np.concatenate([b_ub, [-(value - VALUE_TOL * span)]])
    out = np.zeros((nx, 2))
    sols = []
    for s in range(nx):
        for j, sign in enumerate([1.0, -1.0]):
            c = np.zeros(A_ub2.shape[1])
            c[s] = sign
            r = linprog(c, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=t03.HIGHS)
            assert r.status == 0, r.message
            out[s, j] = sign * r.fun
            sols.append(r.x[:nx])
    X = np.array(sols)
    rank = int(np.linalg.matrix_rank(X - X[0], tol=1e-5)) if len(X) > 1 else 0
    return out, rank


def one(name):
    raw = t03.export(name)
    game = t03.build(name, raw)
    eng = t03.Engine(game)
    span = game.range
    sf = game.sf
    # LP vertex and relative-interior equilibrium, as topic 06's traits
    star, star_int, values = [], [], []
    for p in (0, 1):
        value, x = sf.solve(p)
        values.append(value)
        x = t01.clean(game.tp[p], np.maximum(x, 0.0), 1e-12)
        star.append(x)
        xi, _, _ = t01.interior(sf, p, value, x, span)
        star_int.append(t01.clean(game.tp[p], xi, 0.0))
    found = None
    for start, plans in (("star", star), ("star_int", star_int)):
        nc, pure = pure_point(game, plans, span)
        if nc < 1e-9:
            found = (start, nc, pure)
            break
    if found is None:
        print(f"{name}: no pure point found", flush=True)
        return {"game": name, "range": span, "pure_from": "none", "pure_nc": nc}, []
    start, pure_nc, pure = found
    z = [eng.to_internal(p, pure[p]) for p in (0, 1)]
    dm, pm = t03.delta_measures(eng, z)
    row = {"game": name, "range": span, "pure_from": start, "pure_nc": pure_nc,
           "sequences_p1": len(pure[0]), "sequences_p2": len(pure[1])}
    seq_rows = []
    for p in (0, 1):
        px = eng.px[p]
        rng, rank = ranges(sf, p, values[p], span)
        width = rng[:, 1] - rng[:, 0]
        free = width > WIDE
        row[f"free_p{p + 1}"] = int(free.sum())
        row[f"max_width_p{p + 1}"] = float(width.max())
        row[f"dim_lb_p{p + 1}"] = rank
        W = t03.cf_reach(eng, p, z[1 - p])
        ids = game.tp[p].ids
        m = pm[p]
        sel = m["reached"].copy()
        sel[0] = False
        un = sel & ~m["played"]
        gaps = m["gap"]
        cfw = np.zeros(px.n)
        for j in range(1, px.n):
            cfw[j] = W.get(ids[px.order[px.seq_inf[j]]], 0.0)
        live = cfw > 1e-9
        row[f"unplayed_p{p + 1}"] = int(un.sum())
        row[f"ties_p{p + 1}"] = int((un & (gaps <= t03.TIE)).sum())
        row[f"ties_live_p{p + 1}"] = int((un & live & (gaps <= t03.TIE)).sum())
        row[f"min_gap_p{p + 1}"] = float(gaps[un].min()) if un.any() else np.nan
        row[f"min_gap_live_p{p + 1}"] = float(gaps[un & live].min()) if (un & live).any() else np.nan
        row[f"min_gap_above_tie_p{p + 1}"] = float(gaps[un & (gaps > t03.TIE)].min()) if (un & (gaps > t03.TIE)).any() else np.nan
        row[f"min_gap_live_above_tie_p{p + 1}"] = (float(gaps[un & live & (gaps > t03.TIE)].min())
                                                    if (un & live & (gaps > t03.TIE)).any() else np.nan)
        # free sequences: where they sit relative to the pure point
        orig_free = np.flatnonzero(free)
        inv = px.inv
        row[f"free_reached_p{p + 1}"] = int(sum(bool(m["reached"][inv[s]]) for s in orig_free))
        row[f"free_live_p{p + 1}"] = int(sum(bool(m["reached"][inv[s]] and live[inv[s]]) for s in orig_free))
        for s in range(1, px.n):
            j = inv[s]
            seq_rows.append({"game": name, "player": p + 1, "sequence": s, "lo": rng[s, 0], "hi": rng[s, 1],
                             "pure_prob": pure[p][s], "reached": bool(m["reached"][j]), "played": bool(m["played"][j]),
                             "gap": gaps[j], "cf_reach": cfw[j]})
    row["ties"] = row["ties_p1"] + row["ties_p2"]
    row["ties_live"] = row["ties_live_p1"] + row["ties_live_p2"]
    row["min_gap"] = np.nanmin([row["min_gap_p1"], row["min_gap_p2"]])
    row["min_gap_live"] = np.nanmin([row["min_gap_live_p1"], row["min_gap_live_p2"]])
    row["delta_a"] = dm["delta_a"]
    row["isolated"] = row["free_p1"] == 0 and row["free_p2"] == 0
    # plain CFR's dynamics
    r, cps, conv, secs = t03.run(eng, "cfr", CFR_STEPS, per_decade=8, keep=False, stop=False)
    x = r.plans()
    row["cfr_last_nc"] = eng.nash_conv(x) / span
    dist_eq = dist_pure = 0.0
    for p in (0, 1):
        orig = eng.to_original(p, x[p])
        _, dist = t03.nearest_equilibrium(game, p, orig)
        dist_eq += dist
        dist_pure += float(np.abs(orig - pure[p]).sum())
    row["cfr_last_dist_eq"] = dist_eq
    row["cfr_last_dist_pure"] = dist_pure
    row["cfr_last_nc_1000"] = next(c["nc"] for c in cps if c["t"] >= 1000)
    print(f"{name}: isolated {row['isolated']}, free {row['free_p1']}/{row['free_p2']}, ties {row['ties']} "
          f"(live {row['ties_live']}), min gap {row['min_gap']:.2e}, min live gap {row['min_gap_live']:.2e}, "
          f"cfr last nc {row['cfr_last_nc']:.2e}", flush=True)
    return row, seq_rows


def lower_priority():
    t06.lower_priority()


def control():
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    deg = t.groupby("game").degenerate.first().astype(bool)
    d = f.loc[deg[deg].index]
    return sorted(d.index[d[["sequences_p1", "sequences_p2"]].max(axis=1) <= 200])


def main(which, jobs):
    lower_priority()
    games = six() if which == "six" else control()
    with Pool(jobs, initializer=lower_priority) as pool:
        out = pool.map(one, games, chunksize=1)
    rows = [r for r, _ in out]
    seqs = [x for _, s in out for x in s]
    d = pd.DataFrame(rows)
    old = pd.read_csv(RESULTS / "t06-full.csv")
    old = old[(old.steps == 5000) & old.rule.isin(["cfr", "pdcfr+"])].drop_duplicates(["game", "rule"], keep="last")
    for rule in ("cfr", "pdcfr+"):
        o = old[old.rule == rule].set_index("game")
        d[f"t06_{rule}_last_nc"] = d.game.map(o.nash_conv_last) / d["range"]
        d[f"t06_{rule}_avg_nc"] = d.game.map(o.nash_conv) / d["range"]
    tag = "f06-pure" if which == "six" else "f06-pure-control"
    d.to_csv(RESULTS / f"{tag}.csv", index=False, float_format="%.6g")
    pd.DataFrame(seqs).to_csv(RESULTS / f"{tag}-seqs.csv", index=False, float_format="%.6g")
    print(f"wrote results/{tag}.csv and {tag}-seqs.csv", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
