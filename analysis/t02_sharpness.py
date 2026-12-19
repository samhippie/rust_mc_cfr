"""Topic 02 tables: cheap and local measures of sharpness. results/t02-tables.md

    python analysis/t02_sharpness.py

Reads experiments/t02_sharpness.py's results (t02-games.csv, t02-perturb.csv,
t02-infosets.csv, t02-runs.csv, t02-crawl.csv, t02-hoffman.csv) for the 136 LP-solvable
mixed games, and sets each estimator against analysis/sharpness.py's sharpness (the
reference) and against E9's outcome: `pdcfr+`'s average NashConv after 5,000 iterations over
the payoff range, log10, floored at 1e-16 (sharpness.py's "avg" column), on E9's half split
(analysis/e10.py `halves`) restricted to the 136, as topic 01's P5 took them. Gzips the
CSVs.
"""

import gzip
import shutil
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402  (E9's half split)
import trace_sharpness  # noqa: E402  (E10's stand-in)

RESULTS = ROOT / "results"
PACKED = ["t02-games.csv", "t02-perturb.csv", "t02-infosets.csv", "t02-runs.csv", "t02-crawl.csv", "t02-hoffman.csv"]
QUARTER = "pdcfr+/guess:cur:1:0.25"
FLOOR = -13.0       # log10 NashConv over the range at which a run counts as at the floor
LINEAR_R2 = 0.9     # a linear phase: OLS fit of the running minimum over the window with R^2 >= this,
LINEAR_DROP = 0.2   # a negative slope, and a fitted drop of at least this many decades over the window
MIN_POINTS = 5


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
    return a[ok].rank().corr(b[ok].rank()), int(ok.sum())


def fmt(rn):
    r, n = rn
    return f"{r:+.2f} ({n})" if n > 2 else "-"


def load():
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    s["log_sharp"] = np.log10(s.sharpness)
    d = pd.read_csv(RESULTS / "e9-full.csv.gz")
    d = d[d.rule == "pdcfr+"]
    last = d.loc[d.groupby("game").steps.idxmax()].set_index("game")
    s["avg"] = np.log10(np.maximum(last.nash_conv / s.range, 1e-16))
    s["last"] = np.log10(np.maximum(last.nash_conv_last / s.range, 1e-16))
    half_a, half_b = e10.halves(sorted(last.index))
    games = sorted(s.index)
    A = [g for g in games if g in set(half_a)]
    B = [g for g in games if g in set(half_b)]
    return s, A, B


# ---------------------------------------------------------------- P1


def p1(out, s, X):
    p = pd.read_csv(source("t02-perturb.csv"))
    for q in (1, 2):
        p[f"r{q}"] = p[f"dist_p{q}"] / p.S
    med = p.groupby(["game", "S"])[["r1", "r2"]].median()
    stab = med.max(axis=1).unstack("S")  # per game and S: the larger player's median distance per unit S
    X["log_stab"] = np.log10(stab).mean(axis=1)  # geometric mean over S
    out += ["## P1. Payoff-perturbation stability", "",
            f"Every terminal payoff gets normal noise of deviation S times the payoff range, S in {list(stab.columns)}, "
            "8 seeds per S; each player's LP is re-solved and the perturbed solution's L-infinity distance to the "
            "original equilibrium set (all strategies guaranteeing within 1e-9 of the range of the value) found by an "
            "LP. Stability: per S, the median over seeds of distance / S, the larger of the two players'; the "
            "estimator is its geometric mean over the four S. Flat games should move more, so the expected sign "
            "against sharpness is negative.", "",
            "| S | Spearman with log sharpness (136) | Median distance / S | Share of (game, seed, player) not moved (< 1e-9) |",
            "|---|---|---|---|"]
    for S in stab.columns:
        moved = p[p.S == S][["dist_p1", "dist_p2"]].to_numpy().ravel()
        out.append(f"| {S:g} | {fmt(spearman(np.log10(stab[S]), s.log_sharp))} | {stab[S].median():.3g} | "
                   f"{(moved < 1e-9).mean():.1%} |")
    out.append(f"| geometric mean over S | {fmt(spearman(X.log_stab, s.log_sharp))} | "
               f"{10 ** X.log_stab.median():.3g} | |")
    ratios = [np.log10(stab[b] / stab[a]) for a, b in zip(stab.columns, stab.columns[1:])]
    out += ["", "Linearity (distance proportional to S): median over games of stability at one S over the S before: "
            + ", ".join(f"{10 ** r.median():.2f}" for r in ratios)
            + f". Product of stability and sharpness (constant if the two were equivalent up to a factor): median "
            f"{10 ** (X.log_stab + s.log_sharp).median():.3g}, 10th to 90th percentile "
            f"{10 ** (X.log_stab + s.log_sharp).quantile(0.1):.3g} to {10 ** (X.log_stab + s.log_sharp).quantile(0.9):.3g}.", ""]
    return stab


# ---------------------------------------------------------------- P2


def window_fit(run, T, span):
    r = run[run.steps <= T].sort_values("steps")
    y = np.log10(np.maximum(np.minimum(r.nash_conv, r.nash_conv_last) / span, 1e-16)).to_numpy()
    y = np.minimum.accumulate(y)
    steps = r.steps.to_numpy()
    hit = np.flatnonzero(y <= FLOOR)
    t_end = steps[hit[0]] if len(hit) else steps[-1]
    w = (steps >= 0.8 * t_end) & (steps <= t_end)
    out = {"t_end": t_end, "floor": bool(len(hit)), "points": int(w.sum()), "y_end": y[steps <= t_end][-1]}
    if w.sum() < MIN_POINTS:
        out.update({"slope": np.nan, "r2": np.nan, "linear": False, "kind": "too few points"})
        return out
    xs, ys = steps[w] / 1000.0, y[w]
    b, a = np.polyfit(xs, ys, 1)
    fit = a + b * xs
    ss = ((ys - ys.mean()) ** 2).sum()
    r2 = 1 - ((ys - fit) ** 2).sum() / ss if ss > 0 else 0.0
    drop = -b * (xs.max() - xs.min())
    linear = bool(b < 0 and r2 >= LINEAR_R2 and drop >= LINEAR_DROP)
    out.update({"slope": b, "r2": r2, "drop": drop, "linear": linear,
                "kind": "linear" if linear else ("flat" if drop < LINEAR_DROP else "not linear")})
    return out


def p2(out, s, X):
    runs = pd.read_csv(source("t02-runs.csv"))
    rows = []
    for game, run in runs.groupby("game"):
        for T in (5000, 20000):
            r = window_fit(run, T, s.loc[game, "range"])
            r.update({"game": game, "T": T})
            rows.append(r)
    f = pd.DataFrame(rows)
    out += ["## P2. Run slope of `pdcfr+` with restarts", "",
            "`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse`, `lab run --est full --steps 20000 --points 200`. "
            "The curve: log10 of the better of the average's and the last iterate's NashConv over the range at each "
            f"checkpoint, as a running minimum (what the restart rule can return). Window: the last 20% of the run before "
            f"it reaches {FLOOR:g} (the floor), or of the whole run if it never does. Linear phase (fixed before looking): "
            f"at least {MIN_POINTS} checkpoints in the window, an OLS fit with negative slope, R^2 >= {LINEAR_R2}, and "
            f"a fitted drop of at least {LINEAR_DROP} decades across the window. Rate: minus the slope, decades per "
            "1,000 iterations.", "",
            "| Budget | Games | Reach the floor | Linear phase | Flat (drop < 0.2) | Not linear | Too few points | "
            "Spearman of log rate with log sharpness, linear games | Same, all games with a fit |",
            "|---|---|---|---|---|---|---|---|---|"]
    for T in (5000, 20000):
        g = f[f["T"] == T].set_index("game")
        lin = g[g.linear]
        k = g.kind.value_counts()
        rate = np.log10(np.maximum(-g.slope, 1e-6))
        out.append(f"| {T:,} | {len(g)} | {int(g.floor.sum())} | {k.get('linear', 0)} | {k.get('flat', 0)} | "
                   f"{k.get('not linear', 0)} | {k.get('too few points', 0)} | "
                   f"{fmt(spearman(rate.loc[lin.index], s.log_sharp.loc[lin.index]))} | "
                   f"{fmt(spearman(rate, s.log_sharp.loc[g.index]))} |")
        X[f"log_rate_{T}"] = rate.where(g.linear)
        X[f"log_rate_all_{T}"] = rate
    g = f[f["T"] == 5000].set_index("game")
    lin = g[g.linear]
    el = np.polyfit(s.log_sharp.loc[lin.index], np.log10(-lin.slope), 1)[0]
    out += ["", f"Elasticity on the {len(lin)} linear games at 5,000 (OLS slope of log rate on log sharpness; restarted "
            f"first-order LP methods have rates proportional to sharpness, slope 1): {el:.2f}. Window ends (the floor or "
            f"5,000): median {g.t_end.median():.0f} iterations, on the linear games {lin.t_end.median():.0f}."]
    q = pd.qcut(s.log_sharp, 4, labels=["flattest", "second", "third", "sharpest"])
    out += ["", "**By quarter of sharpness, 5,000 iterations** (games: linear / reach the floor; median rate where linear)", "",
            "| Quarter | Games | Linear | Reach the floor | Median rate (decades per 1,000) |", "|---|---|---|---|---|"]
    for name in ["flattest", "second", "third", "sharpest"]:
        idx = q.index[q == name]
        h = g.loc[idx]
        out.append(f"| {name} | {len(h)} | {int(h.linear.sum())} | {int(h.floor.sum())} | {(-h.slope[h.linear]).median():.3g} |")
    out.append("")
    return f


# ---------------------------------------------------------------- P3, punishability


def concentration(sub, key="punish", weight="own_reach"):
    """Share of sum(weight / punish) held by the 10% least punishable infosets"""
    sub = sub[sub[key].notna() & (sub[key] > 0)].sort_values(key)
    n = len(sub)
    if n == 0:
        return np.nan, 0, np.nan
    k = ceil(0.1 * n)
    f = (sub[weight] / sub[key]).to_numpy() if weight else (1.0 / sub[key]).to_numpy()
    return f[:k].sum() / f.sum(), n, k / n


def p3(out, s, X):
    inf = pd.read_csv(source("t02-infosets.csv"))
    inf = inf[inf.actions > 1]
    star = inf[inf.profile == "star_int"]
    cheap = inf[inf.profile == "pdcfr1000"].copy()
    cheap.loc[cheap.punish < 1e-9, "punish"] = np.nan
    X["log_punish_min"] = np.log10(star.groupby("game").punish.min())
    X["log_punish_dist_min"] = np.log10(star.groupby("game").punish_dist.min())
    X["log_punish_min_cheap"] = np.log10(cheap.groupby("game").punish.min())
    q = pd.qcut(s.log_sharp, 4, labels=["flattest", "second", "third", "sharpest"])
    rows = []
    for game, sub in star.groupby("game"):
        r = {"game": game, "quarter": q.loc[game], "infosets": len(sub)}
        for name, key, w in [("move", "punish", "own_reach"), ("dist", "punish_dist", "own_reach"),
                             ("plain", "punish", None), ("cf", "punish", "cf_reach")]:
            r[f"share_{name}"], r[f"n_{name}"], r[f"chance_{name}"] = concentration(sub, key=key, weight=w)
        r["share_cheap"] = concentration(cheap[cheap.game == game])[0]
        rows.append(r)
    c = pd.DataFrame(rows).set_index("game")
    out += ["## P3. Is flatness local? Punishability per infoset", "",
            "At the interior equilibrium (star_int, with the opponent's star_int a strictly complementary pair), for "
            "each infoset with at least two actions that its own player reaches and each direction toward a pure "
            "action: the rate at which the player's guarantee falls, exactly (the opponent's best responses to x* "
            "are the strategies inside the opponent's interior support; one LP), per unit of the sequence-space "
            "L-infinity move ('move', P3 as posed) and per unit of distance from the equilibrium set ('dist': the "
            "distance to the set's affine hull, one LP; the local sharpness along that direction). A direction "
            "whose distance is under 1e-9 of its move stays in the set (free). An infoset's punishability is its "
            "least rate over the directions that are not free. Concentration: sort a game's infosets by "
            "punishability and take the share of the sum of own reach / punishability held by the 10% least "
            "punishable (rounded up); under an even spread it would be k/n, about 10%.", "",
            f"{len(star)} infosets (own reach above 1e-9, two actions or more) in the 136 games; {int(star.punish.isna().sum())} have only "
            f"free directions and {int((star.free > 0).sum())} at least one.", "",
            "| Quarter of sharpness | Games | With >= 10 infosets | Median infosets | Median k/n | Median share, move | "
            "Share >= 0.8 (move) | Same, >= 10 infosets | Median share, dist | Share >= 0.8 (dist), >= 10 infosets | "
            "Median share, move, unweighted | Median share, move, cf reach | Median share, cheap profile |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ["flattest", "second", "third", "sharpest"]:
        h = c[c.quarter == name]
        big = h[h.n_move >= 10]
        bigd = h[h.n_dist >= 10]
        out.append(f"| {name} | {len(h)} | {len(big)} | {h.n_move.median():.0f} | {h.chance_move.median():.2f} | "
                   f"{h.share_move.median():.2f} | {(h.share_move >= 0.8).sum()} of {h.share_move.notna().sum()} | "
                   f"{(big.share_move >= 0.8).sum()} of {len(big)} | {h.share_dist.median():.2f} | "
                   f"{(bigd.share_dist >= 0.8).sum()} of {len(bigd)} | {h.share_plain.median():.2f} | "
                   f"{h.share_cf.median():.2f} | {h.share_cheap.median():.2f} |")
    flat = c[c.quarter == "flattest"]
    fb = flat[flat.n_move >= 10]
    out += ["", f"Flattest quarter, games with at least 10 infosets ({len(fb)}): share (move) median {fb.share_move.median():.2f}, "
            f"10th to 90th percentile {fb.share_move.quantile(0.1):.2f} to {fb.share_move.quantile(0.9):.2f}; "
            f"share (dist) median {fb.share_dist.median():.2f}, {fb.share_dist.quantile(0.1):.2f} to {fb.share_dist.quantile(0.9):.2f}.", ""]
    # agreement of the cheap map with the exact one
    m = star.merge(cheap[["game", "player", "infoset", "punish"]], on=["game", "player", "infoset"], suffixes=("", "_cheap"))
    per = []
    for game, sub in m.groupby("game"):
        sub = sub.dropna(subset=["punish", "punish_cheap"])
        if len(sub) < 5:
            continue
        k = ceil(0.1 * len(sub))
        a = set(sub.nsmallest(k, "punish").infoset)
        b = set(sub.nsmallest(k, "punish_cheap").infoset)
        per.append({"game": game, "rho": spearman(sub.punish, sub.punish_cheap)[0], "overlap": len(a & b) / k})
    per = pd.DataFrame(per)
    out += [f"**The cheap map** (`pdcfr+`'s last iterate after 1,000 iterations, one best-response pass per direction, "
            f"eps = 1e-4, rates under 1e-9 dropped) against the exact one (move), per game with at least 5 infosets "
            f"defined in both ({len(per)} games): median Spearman over infosets {per.rho.median():+.2f}; median overlap "
            f"of the two least punishable 10% {per.overlap.median():.0%} (mean {per.overlap.mean():.0%}).", ""]
    # theory check
    wid = s[["width_p1", "width_p2"]].max(axis=1)
    gro = s[["growth_p1", "growth_p2"]].max(axis=1)
    unique = wid <= 0.2 * gro
    out += ["**Theory check.** The L-infinity sharpness alpha is the least rate per unit distance over all directions, "
            "so alpha <= the least punishability (dist) in every game; sharpness.py's measure is at least alpha/2, and "
            "where the equilibrium is unique at most alpha (the minimising direction's largest coordinate leaves the "
            "set's bounding box by its full distance), and then the move and the distance agree. So on unique "
            "equilibria sharpness <= least punishability. Unique here: width at 1e-6 under 0.2 of the growth (a unique "
            f"point's width is growth/9): {int(unique.sum())} games.", "",
            "| log10(least punishability / sharpness) | Unique: min | median | max | Others: min | median | max |",
            "|---|---|---|---|---|---|---|"]
    for col, name in [("log_punish_min", "move"), ("log_punish_dist_min", "dist"), ("log_punish_min_cheap", "cheap")]:
        r = X[col] - s.log_sharp
        out.append(f"| {name} | {r[unique].min():+.2f} | {r[unique].median():+.2f} | {r[unique].max():+.2f} | "
                   f"{r[~unique].min():+.2f} | {r[~unique].median():+.2f} | {r[~unique].max():+.2f} |")
    out.append("")
    return c, star, cheap


# ---------------------------------------------------------------- P5


def p5(out, s, X, A, B):
    path = source("t02-hoffman.csv")
    if not path.exists():
        out += ["## P5. Hoffman constants", "", "(not run)", ""]
        return None
    h = pd.read_csv(path).set_index("game")
    h["exact"] = h.exact_p1 & h.exact_p2
    h["log_inv_h"] = -np.log10(h[["hoffman_p1", "hoffman_p2"]].max(axis=1))
    X["log_inv_h"] = h.log_inv_h.where(h.exact)
    ex = h[h.exact]
    gap = s.log_sharp.loc[h.index] - h.log_inv_h  # log10(sharpness * H)
    out += ["## P5. Hoffman constants", "",
            "The equilibrium set of each player's LP as a system over z = (x, q) with payoffs over the range: "
            "x >= 0, F'q - A'x <= 0, q_0 >= v, Ex = e. Its Hoffman constant H (residual and distance in L-infinity) "
            "from Pena, Vera & Zuluaga's characterisation, H = 1 / min g(J) over the maximal row sets J for which "
            "{G_J w < 0, C w = 0} is feasible, g(J) = min ||G_J'y + C'u||_1 over y >= 0 summing to 1 (an LP); the "
            "maximal J are found as complements of minimal transversals of the infeasible sets (Berge). Exact "
            "within 30 s per player, else a lower bound on H from the sets found feasible plus 100 sets "
            "{i : G_i w < 0} for random w with Cw = 0 (feasible by construction). "
            "Games with at most 100 sequences (both players). 1/H is a sharpness constant for the whole family of "
            "right-hand sides, and the lab's sharpness is at least 1/(2H) (a check).", "",
            f"Attempted on {len(h)} games; exact on {len(ex)} (largest exact: {int(ex[['rows_p1', 'rows_p2']].max(axis=1).max()) if len(ex) else 0} rows).", "",
            "| Games | Number | Median sharpness x H | Within 10x (sharpness x H <= 10) | 100x or more | Min sharpness x H (>= 0.5 expected) |",
            "|---|---|---|---|---|---|"]
    for name, idx in [("exact", ex.index), ("lower bound on H only", h.index[~h.exact])]:
        gg = gap.loc[idx]
        if len(gg):
            out.append(f"| {name} | {len(gg)} | {10 ** gg.median():.3g} | {(gg <= 1).sum()} | {(gg >= 2).sum()} | {10 ** gg.min():.3g} |")
    out.append("")
    out += ["For the lower-bound games sharpness x H is itself only a lower bound, and a weak one: it is below 0.5, which the "
            f"true H cannot be, in {int((gap.loc[h.index[~h.exact]] < np.log10(0.5)).sum())} of them, so they decide nothing.", "",
            "**Against the outcome** (Spearman with `pdcfr+`'s 5,000-iteration NashConv), exact games only:", "",
            "| Measure | All exact | Half A | Half B |", "|---|---|---|---|"]
    ea = [g for g in ex.index if g in set(A)]
    eb = [g for g in ex.index if g in set(B)]
    for col, name in [("log_inv_h", "1/H"), ("log_sharp", "sharpness")]:
        x = X[col] if col in X else s[col]
        out.append(f"| {name} | {fmt(spearman(x.loc[ex.index], s.avg.loc[ex.index]))} | "
                   f"{fmt(spearman(x.loc[ea], s.avg.loc[ea]))} | {fmt(spearman(x.loc[eb], s.avg.loc[eb]))} |")
    out += ["", f"Spearman of 1/H with sharpness, exact games: {fmt(spearman(X.log_inv_h.loc[ex.index], s.log_sharp.loc[ex.index]))}.", ""]
    return h


# ---------------------------------------------------------------- P6


def p6(out, star):
    cr = pd.read_csv(source("t02-crawl.csv"))
    out += ["## P6. Do the flat infosets crawl?", "",
            "E16's crawl test (pokesim-tabular's `shrink_check`), applied to `lab cycle` records of the lab's games: "
            "from T = 1,000, two-iteration means of the behaviour strategy at T, T+200 and T+400; an infoset crawls "
            "if its own reach is above 1e-3, its second move (L1) is above 1e-3 and at least 0.8 of the first, and "
            "the two moves' cosine is above 0.9. E16 ran it on pokesim's e10 under `pdcfr+` with a quarter of the "
            "prediction and no restarts; e10 (8.5 million nodes, a million infosets) is far too big for the LP or a "
            "per-infoset pass here, so this uses the 136 games, with the same rule and, as checks, plain `pdcfr+` and "
            "`pdcfr+/gainp:10:0.6`. Least punishable 10%: by star_int's punishability among the game's infosets that "
            "have one. Chance: the share of the infosets that could crawl (own reach above 1e-3 in the record, "
            "punishability defined) that lie in that 10%; 10,000 permutations within games for the p-value.", "",
            "| Rule, ranking | Games with crawlers | Crawlers | With punishability | In the least punishable 10% | Expected by chance | p (as many or more) | "
            "p (as few or fewer) | Median percentile of crawlers' punishability among the infosets that could crawl | "
            "Crawlers with a free direction | Same, all directions free |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for rule, key in [(QUARTER, "punish"), (QUARTER, "punish_dist"), ("pdcfr+", "punish"), ("pdcfr+/gainp:10:0.6", "punish")]:
        c = cr[cr.rule == rule].merge(star[["game", "infoset", key, "free"]].rename(columns={key: "punish"}),
                                      on=["game", "infoset"], how="left")
        games = sorted(c[c.crawl].game.unique())
        hits = exp = 0.0
        n_crawl = n_def = 0
        free_any = free_all = 0
        perm = np.zeros(10000)
        pct = []
        for game in games:
            g = c[c.game == game]
            defined = g[g.punish.notna()]
            if len(defined) == 0:
                continue
            k = ceil(0.1 * len(defined))
            low = set(defined.nsmallest(k, "punish").infoset)
            cw = g[g.crawl]
            n_crawl += len(cw)
            free_any += int((cw.free > 0).sum())
            free_all += int(cw.punish.isna().sum())
            cwd = cw[cw.punish.notna()]
            n_def += len(cwd)
            hits += cwd.infoset.isin(low).sum()
            pool = defined[defined.own_reach > 1e-3]
            share = pool.infoset.isin(low).mean() if len(pool) else 0.0
            rank = pool.punish.rank(pct=True)
            pct.extend(rank[pool.crawl].tolist())
            exp += share * len(cwd)
            if len(cwd) and len(pool):
                isl = pool.infoset.isin(low).to_numpy()
                for t in range(len(perm)):
                    perm[t] += isl[rng.choice(len(pool), size=min(len(cwd), len(pool)), replace=False)].sum()
        pval, plow = (perm >= hits).mean(), (perm <= hits).mean()
        out.append(f"| `{rule}`, {key} | {len(games)} | {n_crawl} | {n_def} | {int(hits)} ({hits / max(n_def, 1):.0%}) | "
                   f"{exp:.1f} ({exp / max(n_def, 1):.0%}) | {pval:.3g} | {plow:.3g} | {np.median(pct):.2f} | {free_any} | {free_all} |")
    out.append("")
    # gainp's fitted self-feedback k against punishability
    g = cr[(cr.rule == "pdcfr+/gainp:10:0.6") & (cr.k > 0)].merge(star[["game", "infoset", "punish", "cf_reach", "own_reach"]],
                                                                 on=["game", "infoset"], suffixes=("", "_star"))
    g = g[g.punish.notna()]
    per = [spearman(sub.k, sub.punish)[0] for _, sub in g.groupby("game") if len(sub) >= 5]
    out += [f"**The gain's k against punishability.** `/gainp`'s running k (the projected fit of how an infoset's "
            f"regrets answer its own moves, median over the window) at the infosets where it is positive, against "
            f"star_int's punishability: pooled over {len(g)} infosets in {g.game.nunique()} games, Spearman "
            f"{spearman(g.k, g.punish)[0]:+.2f}; within games (at least 5 such infosets, {len(per)} games) median "
            f"{np.nanmedian(per):+.2f}.", ""]


# ---------------------------------------------------------------- summary


def estimators(out, s, X, A, B):
    t = trace_sharpness.traces()
    st = t.groupby("game").apply(trace_sharpness.stand_in, include_groups=False)
    X["trace_stand_in"] = st.stand_in
    X["short_run"] = st.short_run
    rows = [("log_sharp", "LP sharpness (reference)", 1), ("face", "Face sharpness (P4)", 1),
            ("log_stab", "Perturbation stability (P1)", -1), ("log_rate_5000", "Run slope, linear games (P2, 5,000)", 1),
            ("log_rate_all_5000", "Run slope, every fit (5,000)", 1),
            ("log_punish_min", "Least punishability (move), exact at star_int (P3)", 1),
            ("log_punish_dist_min", "Least punishability (dist), exact at star_int", 1),
            ("log_punish_min_cheap", "Least punishability, cheap (pdcfr+ 1,000, one pass)", 1),
            ("trace_stand_in", "E10's stand-in (NashConv / distance to the run's end)", 1),
            ("log_inv_h", "1/H, exact games (P5)", 1), ("short_run", "`pdcfr+`'s own NashConv after 1,000 (E10)", -1)]
    out += ["## Every estimator against the LP's sharpness and against the outcome", "",
            "Spearman (games). The outcome is E9's `pdcfr+` average NashConv at 5,000 (lower is better), so a good "
            "sharpness estimator correlates negatively with it; 'Sign' is the sign a measure should have against "
            "sharpness (stability and the short run's NashConv run the other way). Last column: the last iterate's "
            "NashConv at 5,000 as the outcome, half B.", "",
            "| Estimator | Sign | With LP sharpness | Outcome, half A | Outcome, half B | Outcome, all | Last iterate, half B |",
            "|---|---|---|---|---|---|---|"]
    for col, name, sign in rows:
        if col not in X:
            continue
        x = X[col]
        out.append(f"| {name} | {'+' if sign > 0 else '-'} | {fmt(spearman(x, s.log_sharp))} | "
                   f"{fmt(spearman(x.loc[A], s.avg.loc[A]))} | {fmt(spearman(x.loc[B], s.avg.loc[B]))} | "
                   f"{fmt(spearman(x, s.avg))} | {fmt(spearman(x.loc[B], s['last'].loc[B]))} |")
    out.append("")


def p4(out, s, X, A, B):
    g = pd.read_csv(source("t02-games.csv")).set_index("game")
    X["face"] = np.log10(g.face_sharpness)
    d = X.face - s.log_sharp
    full = (g.face_sequences_p1 == s.sequences_p1) & (g.face_sequences_p2 == s.sequences_p2)
    out += ["## P4. Face sharpness", "",
            "sharpness.py's measurement on the game restricted to the interior equilibrium's support for both players "
            "(own sequences outside it held at 0, the opponent's constraints for sequences outside it dropped), Lu & "
            f"Yang's local constant after identification. The restricted value equals the full one in every game "
            f"(largest gap {max(g.face_value_gap_p1.abs().max(), g.face_value_gap_p2.abs().max()):.1e} of the range). "
            f"The support is the whole game in {int(full.sum())} games.", "",
            f"log10(face / global sharpness): median {d.median():+.2f}, 10th to 90th percentile {d.quantile(0.1):+.2f} "
            f"to {d.quantile(0.9):+.2f}; face sharper in {(d > 0.01).sum()}, flatter in {(d < -0.01).sum()}, equal "
            f"in {(d.abs() <= 0.01).sum()}. Spearman with the global: {fmt(spearman(X.face, s.log_sharp))}.", "",
            "| Measure | Half A | Half B | All | Half B, last iterate | Half B, games where the face differs |", "|---|---|---|---|---|---|"]
    diff = [x for x in B if abs(d.loc[x]) > 0.01]
    for col, name in [("log_sharp", "global sharpness"), ("face", "face sharpness")]:
        x = s[col] if col in s else X[col]
        out.append(f"| {name} | {fmt(spearman(x.loc[A], s.avg.loc[A]))} | {fmt(spearman(x.loc[B], s.avg.loc[B]))} | "
                   f"{fmt(spearman(x, s.avg))} | {fmt(spearman(x.loc[B], s['last'].loc[B]))} | "
                   f"{fmt(spearman(x.loc[diff], s.avg.loc[diff]))} |")
    # bootstrap the half-B difference
    rng = np.random.default_rng(1)
    bs = []
    Bv = np.array(B)
    for _ in range(2000):
        idx = rng.choice(Bv, len(Bv))
        a = s.avg.loc[idx].rank().to_numpy()
        bs.append(abs(np.corrcoef(X.face.loc[idx].rank().to_numpy(), a)[0, 1]) - abs(np.corrcoef(s.log_sharp.loc[idx].rank().to_numpy(), a)[0, 1]))
    out += ["", f"|Spearman| of face minus global on half B, 90% bootstrap interval over B's games: "
            f"{np.quantile(bs, 0.05):+.2f} to {np.quantile(bs, 0.95):+.2f}.", ""]


def main():
    s, A, B = load()
    X = pd.DataFrame(index=s.index)
    X["log_sharp"] = s.log_sharp
    out = ["# Topic 02: cheap and local sharpness", "",
           f"136 LP-solvable mixed games; reference: analysis/sharpness.py's sharpness. Outcome: E9's `pdcfr+` "
           f"average NashConv after 5,000 iterations over the range (log10, floor 1e-16). E9's half split restricted "
           f"to the 136: {len(A)} on half A, {len(B)} on half B. Sharpness against the outcome: half A "
           f"{fmt(spearman(s.log_sharp.loc[A], s.avg.loc[A]))}, half B {fmt(spearman(s.log_sharp.loc[B], s.avg.loc[B]))}.", ""]
    p1(out, s, X)
    p2(out, s, X)
    p4(out, s, X, A, B)
    _, star, _ = p3(out, s, X)
    p5(out, s, X, A, B)
    p6(out, star)
    estimators(out, s, X, A, B)
    (RESULTS / "t02-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("\n".join(out))


if __name__ == "__main__":
    main()
