"""Topic 02's follow-ups: tables. results/f02-tables.md

    python analysis/f02_sharpness.py

Reads experiments/f02_sharpness.py's results (f02-curves.csv, f02-crawl.csv, f02-plateaus.csv,
f02-flat.csv, f02-drift.csv) with the recorded ones they are set against (t02-runs.csv,
rep-t02-curves.csv, t02-crawl.csv, t02-infosets.csv, sharpness.csv), writes
results/f02-tables.md and gzips the f02 CSVs.
"""

import gzip
import importlib.util
import shutil
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PACKED = ["f02-curves.csv", "f02-crawl.csv", "f02-plateaus.csv", "f02-flat.csv", "f02-drift.csv", "f02-drift-check.csv",
          "f02-drift-sign.csv"]
QUARTER = "pdcfr+/guess:cur:1:0.25"
GAINP = "pdcfr+/gainp:10:0.6"
PLAIN = "pdcfr+"
RULES = [QUARTER, PLAIN, GAINP]
SHORT = {QUARTER: "quarter (E16's rule)", PLAIN: "plain `pdcfr+`", GAINP: "`gainp`"}

# analysis/t02_sharpness.py by its path (experiments/ has a module of the same name)
_spec = importlib.util.spec_from_file_location("t02_analysis", ROOT / "analysis" / "t02_sharpness.py")
t02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t02)


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spearman(a, b):
    return t02.spearman(a, b)


def sharp():
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    s["log_sharp"] = np.log10(s.sharpness)
    return s


# ---------------------------------------------------------------- follow-up 1


def window_fit(run, T, span, curve="best", runmin=True):
    """analysis/t02_sharpness.py's window_fit with the curve chosen: 'best' (the better of the
    average and the last iterate, t02's), 'last' (the last iterate); runmin=False fits the curve
    itself rather than its running minimum. With curve='best', runmin=True it is t02's, line for
    line (checked in main)."""
    r = run[run.steps <= T].sort_values("steps")
    nc = np.minimum(r.nash_conv, r.nash_conv_last) if curve == "best" else r.nash_conv_last
    y = np.log10(np.maximum(nc / span, 1e-16)).to_numpy()
    if runmin:
        y = np.minimum.accumulate(y)
    steps = r.steps.to_numpy()
    # the window ends where the curve first reaches the floor (with runmin=False, the curve itself)
    hit = np.flatnonzero(y <= t02.FLOOR)
    t_end = steps[hit[0]] if len(hit) else steps[-1]
    w = (steps >= 0.8 * t_end) & (steps <= t_end)
    out = {"t_end": t_end, "floor": bool(len(hit)), "points": int(w.sum()), "y_end": y[steps <= t_end][-1]}
    if w.sum() < t02.MIN_POINTS:
        out.update({"slope": np.nan, "r2": np.nan, "linear": False, "kind": "too few points"})
        return out
    xs, ys = steps[w] / 1000.0, y[w]
    b, a = np.polyfit(xs, ys, 1)
    fit = a + b * xs
    ss = ((ys - ys.mean()) ** 2).sum()
    r2 = 1 - ((ys - fit) ** 2).sum() / ss if ss > 0 else 0.0
    drop = -b * (xs.max() - xs.min())
    linear = bool(b < 0 and r2 >= t02.LINEAR_R2 and drop >= t02.LINEAR_DROP)
    out.update({"slope": b, "r2": r2, "drop": drop, "linear": linear,
                "kind": "linear" if linear else ("flat" if drop < t02.LINEAR_DROP else "not linear")})
    return out


def fits(curves, s, T, curve, runmin):
    rows = []
    for game, run in curves.groupby("game"):
        f = window_fit(run, T, s.loc[game, "range"], curve, runmin)
        f["game"] = game
        rows.append(f)
    return pd.DataFrame(rows).set_index("game")


def elasticity(f, s, rng=None, draws=2000):
    lin = f[f.linear]
    x, y = s.log_sharp.loc[lin.index].to_numpy(), np.log10(-lin.slope.to_numpy())
    if len(lin) < 3:
        return np.nan, (np.nan, np.nan), len(lin), np.nan
    el = np.polyfit(x, y, 1)[0]
    band = (np.nan, np.nan)
    if rng is not None:
        bs = []
        for _ in range(draws):
            i = rng.integers(0, len(x), len(x))
            if np.ptp(x[i]) > 0:
                bs.append(np.polyfit(x[i], y[i], 1)[0])
        band = (np.quantile(bs, 0.05), np.quantile(bs, 0.95))
    rate = np.log10(np.maximum(-f.slope, 1e-6))
    rho = spearman(rate.loc[lin.index], s.log_sharp.loc[lin.index])[0]
    return el, band, len(lin), rho


def follow_up_1(out, s):
    c = pd.read_csv(source("f02-curves.csv"), dtype={"scale": str})
    rep = pd.read_csv(source("rep-t02-curves.csv"), dtype={"scale": str})
    rec = pd.read_csv(source("t02-runs.csv"))
    # the check: window_fit('best', runmin) is t02's
    for game, run in list(rec.groupby("game"))[:20]:
        a, b = window_fit(run, 5000, s.loc[game, "range"]), t02.window_fit(run, 5000, s.loc[game, "range"])
        assert a["kind"] == b["kind"] and (np.isnan(a["slope"]) or a["slope"] == b["slope"]), game
    runs = [("restart rule, recorded (old binary, plain scoring)", rec, "best", True)]
    for k in ("1", "1.0000000001", "0.9999999999"):
        runs.append((f"restart rule, scale {k} (rep-t02, plain scoring)", rep[rep.scale == k], "best", True))
    runs.append(("restart rule, scale 1 (precise scoring)", c[(c.rule_key == "restart") & (c.scale == "1")], "best", True))
    plain = c[c.rule_key == "plain"]
    for k in ("1", "1.0000000001", "0.9999999999"):
        runs.append((f"plain `pdcfr+`, last iterate, scale {k}", plain[plain.scale == k], "last", True))
    for k in ("1", "1.0000000001", "0.9999999999"):
        runs.append((f"plain `pdcfr+`, last iterate without running minimum, scale {k}", plain[plain.scale == k], "last", False))
    for k in ("1", "1.0000000001", "0.9999999999"):
        runs.append((f"plain `pdcfr+`, better of average and last, scale {k}", plain[plain.scale == k], "best", True))
    out += ["## Follow-up 1. The run slope's elasticity on sharpness: restart rule against plain `pdcfr+`", "",
            "analysis/t02_sharpness.py's predeclared window and linear-phase test, unchanged (window: the last 20% "
            "of the run before the curve reaches 1e-13 of the range, or of the whole budget; linear: at least 5 "
            "checkpoints, OLS slope negative, R^2 >= 0.9, fitted drop >= 0.2 decades). Curve: the running minimum "
            "of log10(NashConv / range) of the better of the average and the last iterate (the restart rule, as in "
            "P2) or of the last iterate (plain `pdcfr+`, the follow-up's primary). Elasticity: OLS slope of log10 "
            "rate on log10 sharpness over the linear games; band: 5-95% over 2,000 bootstrap draws of those games. "
            "Plain `pdcfr+` runs: results/f02-curves.csv (`lab run --jobs 1`, 20,000 iterations, 200 checkpoints a "
            "decade, precise scoring).", "",
            "| Run | Budget | Linear games | Reach 1e-13 | Elasticity | 5-95% band | Spearman, linear games | "
            "Spearman, every fit |", "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(2)
    table = []
    for name, d, curve, runmin in runs:
        for T in (5000, 20000):
            f = fits(d, s, T, curve, runmin)
            el, band, n, rho = elasticity(f, s, rng)
            rate = np.log10(np.maximum(-f.slope, 1e-6))
            allrho = spearman(rate, s.log_sharp.loc[f.index])[0]
            table.append({"run": name, "T": T, "linear": n, "floor": int(f.floor.sum()), "elasticity": el,
                          "lo": band[0], "hi": band[1], "rho": rho, "rho_all": allrho, "fits": f})
            out.append(f"| {name} | {T:,} | {n} | {int(f.floor.sum())} | {el:.2f} | {band[0]:.2f} to {band[1]:.2f} | "
                       f"{rho:+.3f} | {allrho:+.2f} |")
    out.append("")
    # by quarter and the rates themselves, plain pdcfr+ scale 1 at 20,000 against the restart rule's scale 1
    q = pd.qcut(s.log_sharp, 4, labels=["flattest", "second", "third", "sharpest"])
    pick = {r["run"] + str(r["T"]): r["fits"] for r in table}
    out += ["**By quarter of sharpness** (scale 1; linear games, and their median rate in decades per 1,000 iterations)", "",
            "| Quarter | Games | Restart rule 5,000 | Restart rule 20,000 | Plain last 5,000 | Plain last 20,000 |",
            "|---|---|---|---|---|---|"]
    keys = ["restart rule, scale 1 (precise scoring)5000", "restart rule, scale 1 (precise scoring)20000",
            "plain `pdcfr+`, last iterate, scale 15000", "plain `pdcfr+`, last iterate, scale 120000"]
    for name in ["flattest", "second", "third", "sharpest"]:
        idx = q.index[q == name]
        cells = []
        for k in keys:
            f = pick[k].loc[idx]
            lin = f[f.linear]
            cells.append(f"{len(lin)}, {(-lin.slope).median():.3g}")
        out.append(f"| {name} | {len(idx)} | " + " | ".join(cells) + " |")
    out.append("")
    # where both rules are linear: rates compared
    a, b = pick["restart rule, scale 1 (precise scoring)5000"], pick["plain `pdcfr+`, last iterate, scale 120000"]
    both = a.index[a.linear & b.linear]
    ratio = np.log10((-b.slope.loc[both]) / (-a.slope.loc[both]))
    # paired: the same games, linear under both rules at the same budget, per copy
    out += ["**Paired, on the games linear under both rules at the same budget** (restart rule: rep-t02's copy at "
            "that scale, plain scoring, for scales other than 1; plain `pdcfr+`: last iterate). Band: 5-95% over "
            "2,000 bootstrap draws of the common games, the difference drawn on the same games.", "",
            "| Scale | Budget | Common linear games | Restart rule's elasticity | Plain's elasticity | Plain less restart, "
            "5-95% band |", "|---|---|---|---|---|---|"]
    for k in ("1", "1.0000000001", "0.9999999999"):
        rname = "restart rule, scale 1 (precise scoring)" if k == "1" else f"restart rule, scale {k} (rep-t02, plain scoring)"
        for T in (5000, 20000):
            fa, fb = pick[rname + str(T)], pick[f"plain `pdcfr+`, last iterate, scale {k}" + str(T)]
            common = fa.index[fa.linear & fb.linear]
            x = s.log_sharp.loc[common].to_numpy()
            ya, yb = np.log10(-fa.slope.loc[common].to_numpy()), np.log10(-fb.slope.loc[common].to_numpy())
            ea, eb = np.polyfit(x, ya, 1)[0], np.polyfit(x, yb, 1)[0]
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(x), len(x))
                bs.append(np.polyfit(x[i], yb[i], 1)[0] - np.polyfit(x[i], ya[i], 1)[0])
            out.append(f"| {k} | {T:,} | {len(common)} | {ea:.2f} | {eb:.2f} | {eb - ea:+.2f} ({np.quantile(bs, 0.05):+.2f} to "
                       f"{np.quantile(bs, 0.95):+.2f}) |")
    out.append("")
    out += [f"Games linear under both the restart rule (5,000) and plain `pdcfr+`'s last iterate (20,000), scale 1: "
            f"{len(both)}; plain's rate over the restart rule's, median {10 ** ratio.median():.2f} (10th to 90th "
            f"percentile {10 ** ratio.quantile(0.1):.2f} to {10 ** ratio.quantile(0.9):.2f}). Window ends, plain last "
            f"iterate at 20,000, linear games: median {b[b.linear].t_end.median():.0f} iterations; restart rule at "
            f"5,000: {a[a.linear].t_end.median():.0f}.", ""]
    return table


# ---------------------------------------------------------------- main


def main():
    s = sharp()
    out = ["# Topic 02 follow-ups", "",
           "136 LP-solvable mixed games (results/sharpness.csv); sharpness is analysis/sharpness.py's. Fixed lab "
           "binary (target-alt2, 5ff558e), precise NashConv unless a row says otherwise.", ""]
    follow_up_1(out, s)
    for extra in (follow_up_3_4, follow_up_2):
        try:
            extra(out, s)
        except FileNotFoundError as e:
            out += [f"({extra.__name__}: no results yet: {e})", ""]
    (RESULTS / "f02-tables.md").write_text("\n".join(out), encoding="utf-8")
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


CYCLE_SCALES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]


def p6_test(c, star, key="punish", rng=None, perms=10000):
    """analysis/t02_sharpness.py's P6 test on a crawl table c (game, infoset, own_reach, crawl):
    the crawlers in each game's least punishable 10% (star_int's punishability among the game's
    infosets that have one), against the share of the infosets that could crawl (own reach above
    1e-3, punishability defined) that lie in it; permutations within games"""
    rng = rng or np.random.default_rng(0)
    c = c.merge(star[["game", "infoset", key]].rename(columns={key: "punish"}), on=["game", "infoset"], how="left")
    games = sorted(c[c.crawl].game.unique())
    hits = exp = 0.0
    n_crawl = n_def = 0
    perm = np.zeros(perms)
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
        cwd = cw[cw.punish.notna()]
        n_def += len(cwd)
        hits += cwd.infoset.isin(low).sum()
        pool = defined[defined.own_reach > 1e-3]
        share = pool.infoset.isin(low).mean() if len(pool) else 0.0
        pct.extend(pool.punish.rank(pct=True)[pool.crawl].tolist())
        exp += share * len(cwd)
        if len(cwd) and len(pool):
            isl = pool.infoset.isin(low).to_numpy()
            m = min(len(cwd), len(pool))
            for t in range(perms):
                perm[t] += isl[rng.choice(len(pool), size=m, replace=False)].sum()
    return {"games": len(games), "crawlers": n_crawl, "defined": n_def, "hits": int(hits), "expected": exp,
            "p_more": (perm >= hits).mean(), "p_less": (perm <= hits).mean(),
            "pct_median": float(np.median(pct)) if pct else np.nan}


def p6_row(name, r):
    return (f"| {name} | {r['games']} | {r['crawlers']} | {r['defined']} | {r['hits']} ({r['hits'] / max(r['defined'], 1):.0%}) | "
            f"{r['expected']:.1f} ({r['expected'] / max(r['defined'], 1):.0%}) | {r['p_more']:.3g} | {r['p_less']:.3g} | "
            f"{r['pct_median']:.2f} |")


P6_HEAD = ["| Crawler set | Games with crawlers | Crawlers | With punishability | In the least punishable 10% | "
           "Expected by chance | p (as many or more) | p (as few or fewer) | Median percentile of crawlers' "
           "punishability |", "|---|---|---|---|---|---|---|---|---|"]


def matched_null(c, star, covars, k=5, rng=None, draws=10000):
    """Follow-up 4: each crawler's k nearest non-crawling infosets in the same game that could crawl
    (own reach above 1e-3, punishability defined), on the covariates (their percentile ranks over
    all such infosets, of log10 floored at 1e-12); the matched chance rate is the mean share of
    matches in the least punishable 10%. c has game, infoset, own_reach, crawl, control (may
    serve as a match) and the covariates."""
    rng = rng or np.random.default_rng(0)
    c = c.merge(star[["game", "infoset", "punish"]], on=["game", "infoset"], how="left")
    pool_all = c[c.punish.notna() & (c.own_reach > 1e-3)].copy()
    for v in covars:
        # log10, floored at 1e-12 (a quarter of the pool has no signal at all); matched on pooled percentile ranks
        pool_all[f"z_{v}"] = np.log10(np.maximum(pool_all[v].fillna(0.0), 1e-12))
        pool_all[f"r_{v}"] = pool_all[f"z_{v}"].rank(pct=True)
    hits, matched, n, draws_hits = 0, 0.0, 0, np.zeros(draws)
    bal = {"crawler": [], "match": [], "pool": []}
    gaps = []
    for game, g in c[c.crawl].groupby("game"):
        defined = c[(c.game == game) & c.punish.notna()]
        if len(defined) == 0:
            continue
        kk = ceil(0.1 * len(defined))
        low = set(defined.nsmallest(kk, "punish").infoset)
        pool = pool_all[pool_all.game == game]
        cw = pool[pool.crawl]
        ctrl = pool[~pool.crawl & pool.control]
        if len(cw) == 0 or len(ctrl) == 0:
            continue
        Z = np.column_stack([ctrl[f"r_{v}"] for v in covars])
        ctrl_low = ctrl.infoset.isin(low).to_numpy()
        for _, row in cw.iterrows():
            z = np.array([row[f"r_{v}"] for v in covars])
            dist = np.sqrt(((Z - z) ** 2).sum(axis=1))
            near = np.argsort(dist, kind="stable")[:k]
            gaps.append(dist[near].mean())
            hits += int(row.infoset in low)
            matched += ctrl_low[near].mean()
            n += 1
            draws_hits += ctrl_low[near][rng.integers(0, len(near), draws)]
            bal["crawler"].append(np.array([row[f"z_{v}"] for v in covars]))
            bal["match"].append(np.column_stack([ctrl[f"z_{v}"] for v in covars]).take(near, axis=0).mean(axis=0))
        bal["pool"] += [np.array([r[f"z_{v}"] for v in covars]) for _, r in pool.iterrows()]
    med = {kname: np.median(np.array(vals), axis=0) if vals else np.full(len(covars), np.nan) for kname, vals in bal.items()}
    return {"n": n, "hits": hits, "matched": matched, "p_more": (draws_hits >= hits).mean(),
            "p_less": (draws_hits <= hits).mean(), "balance": med, "gap": float(np.median(gaps)) if gaps else np.nan}


def follow_up_3_4(out, s):
    d = pd.read_csv(source("f02-crawl.csv"), dtype={"scale": str})
    rec = pd.read_csv(source("t02-crawl.csv"))
    inf = pd.read_csv(source("t02-infosets.csv"))
    star = inf[(inf.actions > 1) & (inf.profile == "star_int")][["game", "infoset", "punish", "punish_dist", "free"]]
    key = ["game", "infoset"]
    out += ["## Follow-up 3. Are crawler labels stable?", "",
            "`lab cycle --steps 999 --window 401` with the fixed binary under P6's three rules, on five rounding "
            "copies of each of the 136 games (scales " + ", ".join(CYCLE_SCALES) + "), E16's crawl test as "
            "experiments/t02_sharpness.py applies it (results/f02-crawl.csv). Overlap: |A and B| / |A or B| of "
            "two runs' crawler sets, pooled over games. Recorded: results/t02-crawl.csv (old binary).", "",
            "| Rule | Crawlers per copy | Games with crawlers per copy | Overlap between copies (10 pairs): lowest, median, "
            "highest | Recorded's overlap with each copy | Crawl in all 5 copies | In all of the first 3 | In any copy | "
            "Games with crawlers in all 5 |", "|---|---|---|---|---|---|---|---|---|"]
    sets = {}
    stable = {}
    for rule in RULES:
        x = d[d.rule == rule]
        per = {sc: set(map(tuple, x[(x.scale == sc) & x.crawl][key].to_numpy())) for sc in CYCLE_SCALES}
        sets[rule] = per
        r = rec[(rec.rule == rule) & rec.crawl]
        recset = set(map(tuple, r[key].to_numpy()))
        jac = lambda a, b: len(a & b) / max(len(a | b), 1)  # noqa: E731
        pairs = [jac(per[a], per[b]) for i, a in enumerate(CYCLE_SCALES) for b in CYCLE_SCALES[i + 1:]]
        vs_rec = [jac(recset, per[a]) for a in CYCLE_SCALES]
        allc = set.intersection(*per.values())
        first3 = set.intersection(*[per[sc] for sc in CYCLE_SCALES[:3]])
        anyc = set.union(*per.values())
        stable[rule] = allc
        out.append(f"| {SHORT[rule]} | {', '.join(str(len(per[sc])) for sc in CYCLE_SCALES)} | "
                   f"{', '.join(str(len({g for g, _ in per[sc]})) for sc in CYCLE_SCALES)} | "
                   f"{min(pairs):.0%}, {np.median(pairs):.0%}, {max(pairs):.0%} | "
                   f"{', '.join(f'{v:.0%}' for v in vs_rec)} (recorded {len(recset)}) | {len(allc)} | {len(first3)} | "
                   f"{len(anyc)} | {len({g for g, _ in allc})} |")
    out.append("")
    # recomputed P6
    out += ["**P6 recomputed** (analysis/t02_sharpness.py's test; the pool and own reach from the unscaled copy; "
            "10,000 permutations within games)", ""] + P6_HEAD
    rows = {}
    base = d[d.scale == "1"].copy()
    for rule in RULES:
        rr = rec[rec.rule == rule]
        rows[(rule, "recorded")] = p6_test(rr[["game", "infoset", "own_reach", "crawl"]], star, rng=np.random.default_rng(0))
        out.append(p6_row(f"{SHORT[rule]}, recorded (old binary, one run)", rows[(rule, "recorded")]))
        b = base[base.rule == rule][["game", "infoset", "own_reach", "crawl"]].copy()
        rows[(rule, "copy1")] = p6_test(b, star, rng=np.random.default_rng(0))
        out.append(p6_row(f"{SHORT[rule]}, fixed binary, unscaled copy only", rows[(rule, "copy1")]))
        for label, st in (("all 5 copies", stable[rule]),
                          ("all of the first 3 copies", set.intersection(*[sets[rule][sc] for sc in CYCLE_SCALES[:3]]))):
            b2 = b.copy()
            b2["crawl"] = [tuple(v) in st for v in b2[key].to_numpy()]
            rows[(rule, label)] = p6_test(b2, star, rng=np.random.default_rng(0))
            out.append(p6_row(f"{SHORT[rule]}, crawls in {label}", rows[(rule, label)]))
        # per copy, the hits share and p
    out.append("")
    out += ["**P6 per copy** (each copy's own crawlers and pool): crawlers in the least punishable 10% / expected; p (as many or more)", "",
            "| Rule | " + " | ".join(f"scale {sc}" for sc in CYCLE_SCALES) + " |", "|---|" + "---|" * len(CYCLE_SCALES)]
    for rule in RULES:
        cells = []
        for sc in CYCLE_SCALES:
            b = d[(d.scale == sc) & (d.rule == rule)][["game", "infoset", "own_reach", "crawl"]]
            r = p6_test(b, star, rng=np.random.default_rng(0), perms=2000)
            cells.append(f"{r['hits']} / {r['expected']:.1f}; p {r['p_more']:.2g}")
        out.append(f"| {SHORT[rule]} | " + " | ".join(cells) + " |")
    out.append("")
    # gainp's k against punishability on the fixed binary, unscaled copy
    g = base[(base.rule == GAINP) & (base.k > 0)].merge(star[["game", "infoset", "punish"]], on=key)
    g = g[g.punish.notna()]
    per = [spearman(sub.k, sub.punish)[0] for _, sub in g.groupby("game") if len(sub) >= 5]
    out += [f"**The gain's k against punishability, fixed binary (unscaled copy).** Pooled over {len(g)} infosets in "
            f"{g.game.nunique()} games, Spearman {spearman(g.k, g.punish)[0]:+.2f}; within games (at least 5, "
            f"{len(per)} games) median {np.nanmedian(per):+.2f}. Recorded: +0.46 pooled, +0.21 within games.", ""]

    # ---------------------------------------------------------------- follow-up 4
    out += ["## Follow-up 4. A matched null for P6", "",
            "Each crawler's 5 nearest non-crawling infosets in the same game that could crawl (own reach above 1e-3 "
            "and a punishability), on own reach and regret signal, as percentile ranks over all such infosets "
            "(Euclidean distance on the two ranks). Regret signal: the median over the record's 401 iterations of the infoset's "
            "largest |instantaneous regret| over the payoff range. Secondary: the same with the regrets' step (the "
            "summed |instantaneous regret| over the positive regret sum) as the second covariate. Matched rate: the "
            "mean share of the matches in the least punishable 10%. p: 10,000 draws of one match per crawler. "
            "Controls must not crawl in any copy; the crawler sets are those that crawl in all 5 copies, and the "
            "unscaled copy's alone; covariates from the unscaled copy.", "",
            "| Rule, crawler set | Matching on | Crawlers | In the least punishable 10% | Matched rate | Ratio | "
            "p (as many or more) | p (as few or fewer) | Unmatched chance rate | Median log10 own reach: crawlers, "
            "matches, pool | Median log10 second covariate (floor 1e-12): crawlers, matches, pool | Median match distance (percentile points) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    anyc = {rule: set.union(*sets[rule].values()) for rule in RULES}
    m4 = {}
    for rule in RULES:
        b = base[base.rule == rule].copy()
        tup = [tuple(v) for v in b[key].to_numpy()]
        for label, crawlset, control in (("all 5 copies", stable[rule], [t not in anyc[rule] for t in tup]),
                                         ("unscaled copy", sets[rule]["1"], [t not in sets[rule]["1"] for t in tup])):
            b2 = b.copy()
            b2["crawl"] = [t in crawlset for t in tup]
            b2["control"] = control
            unm = rows.get((rule, "all 5 copies" if label == "all 5 copies" else "copy1"))
            for covars in (["own_reach", "signal"], ["own_reach", "step_rel"]):
                r = matched_null(b2, star, covars, rng=np.random.default_rng(0))
                m4[(rule, label, covars[1])] = r
                bal = r["balance"]
                out.append(f"| {SHORT[rule]}, {label} | own reach, {covars[1]} | {r['n']} | {r['hits']} "
                           f"({r['hits'] / max(r['n'], 1):.0%}) | {r['matched']:.1f} ({r['matched'] / max(r['n'], 1):.0%}) | "
                           f"{r['hits'] / max(r['matched'], 1e-9):.2f} | {r['p_more']:.3g} | {r['p_less']:.3g} | "
                           f"{unm['expected'] / max(unm['defined'], 1):.0%} | "
                           f"{bal['crawler'][0]:.2f}, {bal['match'][0]:.2f}, {bal['pool'][0]:.2f} | "
                           f"{bal['crawler'][1]:.2f}, {bal['match'][1]:.2f}, {bal['pool'][1]:.2f} | {100 * r['gap']:.1f} |")
    out.append("")
    # the guess behind the follow-up: do crawlers have more signal, and does signal go with punishability?
    out += ["**The regret signal, crawlers and punishability** (unscaled copy; infosets that could crawl)", "",
            "| Rule | Median percentile of crawlers' signal in their game's pool (all 5 copies) | Spearman of signal "
            "with punishability, pooled | Same, within games (median, games with >= 5) |", "|---|---|---|---|"]
    for rule in RULES:
        b = base[base.rule == rule].merge(star[["game", "infoset", "punish"]], on=key, how="left")
        pool = b[b.punish.notna() & (b.own_reach > 1e-3)].copy()
        pool["st"] = [tuple(v) in stable[rule] for v in pool[key].to_numpy()]
        pct = []
        for _, g in pool.groupby("game"):
            if g.st.any():
                pct += g.signal.rank(pct=True)[g.st].tolist()
        within = [spearman(g.signal, g.punish)[0] for _, g in pool.groupby("game") if len(g) >= 5]
        out.append(f"| {SHORT[rule]} | {np.median(pct):.2f} | {spearman(pool.signal, pool.punish)[0]:+.2f} | "
                   f"{np.nanmedian(within):+.2f} |")
    out.append("")
    return rows, m4


def follow_up_2(out, s):
    dr = pd.read_csv(source("f02-drift.csv"), dtype={"scale": str})
    fl = pd.read_csv(source("f02-flat.csv"))
    pl = pd.read_csv(source("f02-plateaus.csv"), dtype={"scale": str})
    n_games = pl.groupby("scale").t1.count()
    out += ["## Follow-up 2. Do plateaus drift along the joint flat direction?", "",
            "Plateau (fixed before looking): on plain `pdcfr+`'s run curve (results/f02-curves.csv), the longest "
            "stretch of at least 500 iterations, starting at iteration 500 or later, over which the running minimum "
            "of log10(last iterate's NashConv / range) falls by less than 0.3 decades and stays above -12 "
            f"(results/f02-plateaus.csv). Copies: scale 1 and 1.0000000001 (plain rule). Games with a plateau: "
            f"{n_games.get('1', 0)} (scale 1), {n_games.get('1.0000000001', 0)} (scale 1.0000000001), of 136.",
            "",
            "Drift: the two-iteration midpoint (removes a period-2 cycle) of each player's realisation plan, from "
            "`lab cycle` at the plateau's ends (and at three points between, for 4 segments), end less start. Flat "
            "direction d, per player: sharpness.py's ranges at 1e-6 and 1e-5 of the range; the sequence whose range "
            "grows most, on its faster-growing side; x1 the point nearest star_int (L1) that attains the extreme at "
            "1e-6, x2 the point nearest x1 that attains it at 1e-5; d = x2 - x1. Cosines are over the player's "
            "sequences (the empty one left out). Random baseline: 1,000 random realisation plans y (uniform "
            "Dirichlet at every infoset), directions y - (midpoint at the plateau's start), their |cos| with d. "
            "Error: the midpoint at the start less its L1-nearest point of the player's equilibrium set (within "
            "1e-9 of the range). Hull: the linear space of the equilibrium set's affine hull from star_int's "
            "supports (as punishability_lp's); 'off the hull' is the part of a vector orthogonal to it (moving "
            "inside the hull costs nothing to first order). Primary: the binding player (the larger growth, whose "
            "sharpness is the game's), all plateaus.", ""]
    try:
        ck = pd.read_csv(source("f02-drift-check.csv"), dtype={"scale": str})
        rel = lambda col: (ck[col] / ck.nash_conv_last - 1).abs()  # noqa: E731  (both in payoff units)
        out += [f"Check (results/f02-drift-check.csv): `lab run`'s last iterate at checkpoint t is player 1's "
                f"iterate at `lab cycle`'s step t with player 2's at step t + 1 (alternating updates). At the "
                f"{len(ck)} plateau starts, that pairing's NashConv matches `lab run`'s to a median relative "
                f"{rel('nc_p1_0_p2_1').median():.1e} (largest {rel('nc_p1_0_p2_1').max():.1e}); both at step t: "
                f"median {rel('nc_p1_0_p2_0').median():.1e}, largest {rel('nc_p1_0_p2_0').max():.1e}. So `lab cycle` "
                f"follows `lab run`'s trajectory.", ""]
    except FileNotFoundError:
        pass
    out += [f"The flat-direction LPs reproduce sharpness.csv's growth (largest relative gap "
            f"{np.abs(fl.growth / fl.growth_recorded - 1).max():.1e}). d with outer delta 3e-6 instead of 1e-5: "
            f"|cos| median {fl.cos_check.median():.3f}, lowest {fl.cos_check.min():.3f}.", ""]
    b = fl.merge(dr[dr.binding][["game", "player"]].drop_duplicates(), on=["game", "player"])
    out += [f"**The flat directions** ({fl.game.nunique()} games, both players): infosets whose behaviour d changes "
            f"(at least 1e-3 of its largest change), median {fl.d_infosets.median():.0f}, range {fl.d_infosets.min()} to "
            f"{fl.d_infosets.max()}; more than one infoset in {(fl.d_infosets > 1).mean():.0%} of (game, player); binding "
            f"player: median {b.d_infosets.median():.0f}, more than one in {(b.d_infosets > 1).mean():.0%}. Hull "
            f"dimension 0 (star_int's supports pin a single point) for {(fl.hull_dim == 0).sum()} of {len(fl)} (game, "
            f"player); share of d's length inside the hull where it isn't: median "
            f"{fl[fl.hull_dim > 0].d_in_hull.median():.2f}.", ""]
    out += ["| Rows | Scale | Plateaus | Median |cos(drift, d)| | Median random |cos(r, d)| | Above the random 90th "
            "percentile | Median percentile among random | Median segment |cos| | Median share of the drift inside "
            "the hull | Median |cos| off the hull | Median random, off the hull | Median |cos(error, d)| | Median "
            "random |cos(r, error)| |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = [("binding player", lambda x: x[x.binding]),
              ("binding, hull dimension 0", lambda x: x[x.binding & (x.hull_dim == 0)]),
              ("binding, hull dimension > 0", lambda x: x[x.binding & (x.hull_dim > 0)]),
              ("binding, unique by sharpness.csv's widths", lambda x: x[x.binding & x.unique]),
              ("other player", lambda x: x[~x.binding]), ("both players", lambda x: x)]
    res = {}
    for name, f in groups:
        for sc in ("1", "1.0000000001"):
            x = f(dr[dr.scale == sc])
            res[(name, sc)] = x
            if len(x) == 0:
                continue
            out.append(f"| {name} | {sc} | {len(x)} | {x.cos.median():.2f} | {x.rand_d_median.median():.2f} | "
                       f"{(x.cos > x.rand_d_p90).sum()} of {len(x)} | {x.pct_vs_rand_d.median():.2f} | "
                       f"{x.seg_cos_median.median():.2f} | {x.drift_in_hull.median():.2f} | {x.cos_perp.median():.2f} | "
                       f"{x.rand_perp_median.median():.2f} | {x.cos_err.median():.2f} | {x.rand_err_median.median():.2f} |")
    out += ["**Control for the single direction**: the same construction for one sequence drawn at random among the "
            "sharper ones (range growing 1e-3 to 0.1 times as fast as the fastest), on the plateaus where the game has "
            "such a sequence.", "",
            "| Rows | Scale | Plateaus with a control | Median |cos(drift, d)| | Median |cos(drift, control)| | d above "
            "the control |", "|---|---|---|---|---|---|"]
    for name, f in groups[:3] + groups[4:]:
        for sc in ("1", "1.0000000001"):
            x = f(dr[dr.scale == sc])
            x = x[x.cos_ctrl.notna()]
            if len(x):
                out.append(f"| {name} | {sc} | {len(x)} | {x.cos.median():.2f} | {x.cos_ctrl.median():.2f} | "
                           f"{(x.cos > x.cos_ctrl).sum()} of {len(x)} |")
    out.append("")
    # the drift against the error, signed (experiments/f02_sharpness.py drift-sign)
    sg = pd.read_csv(source("f02-drift-sign.csv"), dtype={"scale": str})
    out += ["**Which way the drift goes** (results/f02-drift-sign.csv): the signed cosine of the drift with the error "
            "at the plateau's start (negative: towards the L1-nearest equilibrium point), and the error's L1 length at "
            "the plateau's end over its start. Binding player.", "",
            "| Rows | Scale | Plateaus | Median signed cos(drift, error) | Negative | Median |cos(drift, error)| | "
            "Median error end / start | Error shrinks | Median drift / error at start (L1) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for label, f in (("binding player", lambda x: x), ("binding, hull dimension 0", lambda x: x[x.hull_dim == 0]),
                     ("binding, hull dimension > 0", lambda x: x[x.hull_dim > 0])):
        for sc in ("1", "1.0000000001"):
            x = f(sg[sg.binding & (sg.scale == sc)])
            out.append(f"| {label} | {sc} | {len(x)} | {x.cos_err_drift_signed.median():+.2f} | "
                       f"{(x.cos_err_drift_signed < 0).sum()} of {len(x)} | {x.cos_err_drift_signed.abs().median():.2f} | "
                       f"{(x.err_l1_end / x.err_l1_start).median():.2f} | {(x.err_l1_end < x.err_l1_start).sum()} of {len(x)} | "
                       f"{(x.drift_l1 / x.err_l1_start).median():.2f} |")
    x = sg[sg.binding & (sg.scale == "1")]
    small = x.err_l1_start < 1e-4
    out += ["", f"Plateaus whose start is already within 1e-4 (L1) of the equilibrium set, binding player, scale 1: "
            f"{small.sum()} of {len(x)}; among the others, signed cosine median "
            f"{x[~small].cos_err_drift_signed.median():+.2f}, negative in {(x[~small].cos_err_drift_signed < 0).sum()} of "
            f"{(~small).sum()}.", ""]
    # the near-flat span
    if "near_share" in dr:
        out += ["**The near-flat span.** The same construction for every sequence whose range grows at least a tenth as "
                "fast as the fastest (local sharpness within 10x of the game's; at most the 20 fastest), and the span "
                "of those directions. Share: |projection of the drift on the span| / |drift| (the cosine of the angle "
                "to the span); random: the same for the random directions. Off the hull: the drift, the directions "
                "and the random directions with the hull's linear space projected out first. Control: the same "
                "construction for as many sequences drawn at random among those whose range grows between 1e-3 and "
                "0.1 times as fast as the fastest (sharper directions built the same way).", "",
                "| Rows | Scale | Plateaus | Median near-flat sequences | Median span dimension | Median share | "
                "Median random share | Median percentile among random | Off the hull: median share | Off the hull: "
                "median random | Off the hull: median percentile | Control span dimension | Control: median share | "
                "Control: median random | Control, off the hull: median share | Near-flat share above the control's |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        flk = fl.set_index(["game", "player"])
        for name, f in groups:
            for sc in ("1", "1.0000000001"):
                x = f(dr[dr.scale == sc])
                if len(x) == 0:
                    continue
                meta = flk.loc[list(zip(x.game, x.player))]
                out.append(f"| {name} | {sc} | {len(x)} | {meta.near_count.median():.0f} | {meta.near_dim.median():.0f} | "
                           f"{x.near_share.median():.2f} | {x.near_rand_median.median():.2f} | {x.near_pct.median():.2f} | "
                           f"{x.near_perp_share.median():.2f} | {x.near_perp_rand_median.median():.2f} | "
                           f"{x.near_perp_pct.median():.2f} | {meta.ctrl_dim.median():.0f} | {x.ctrl_share.median():.2f} | "
                           f"{x.ctrl_rand_median.median():.2f} | {x.ctrl_perp_share.median():.2f} | "
                           f"{(x.near_share > x.ctrl_share).sum()} of {int(x.ctrl_share.notna().sum())} |")
        out.append("")
    # the level variant
    out += ["**The flat direction at the plateau's own level** (deltas NashConv(midpoint at the plateau's start) / range "
            "and a tenth of it, clipped to [1e-8, 1e-3], tight LP tolerances): the binding player", "",
            "| Scale | Plateaus | Median level (log10) | Same sequence as d | Median |cos(d_level, d)| | Median local "
            "sharpness at the level over sharpness.csv's (log10) | Median |cos(drift, d_level)| | Median random | "
            "Above the random median | Median |cos(error, d_level)| |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sc in ("1", "1.0000000001"):
        x = dr[(dr.scale == sc) & dr.binding].copy()
        ratio = np.log10(x.lvl_sharpness / s.loc[x.game, "sharpness"].to_numpy())
        out.append(f"| {sc} | {len(x)} | {np.log10(x.level).median():.1f} | {x.lvl_same_seq.sum()} of {len(x)} | "
                   f"{x.cos_lvl_d.median():.2f} | {ratio.median():+.2f} | {x.cos_lvl.median():.2f} | "
                   f"{x.rand_lvl_median.median():.2f} | {(x.pct_vs_rand_lvl > 0.5).sum()} of {len(x)} | "
                   f"{x.cos_err_lvl.median():.2f} |")
    out.append("")
    # does alignment go with anything? sharpness, plateau level, stall
    x = dr[(dr.scale == "1") & dr.binding].copy()
    x["log_sharp"] = s.loc[x.game, "log_sharp"].to_numpy()
    out += [f"Within the binding player's plateaus (scale 1): Spearman of |cos(drift, d)| with log sharpness "
            f"{spearman(x.cos, x.log_sharp)[0]:+.2f}, with the sequences {spearman(x.cos, x.sequences)[0]:+.2f}, with "
            f"the random baseline {spearman(x.cos, x.rand_d_median)[0]:+.2f}, with log plateau level "
            f"{spearman(x.cos, np.log10(x.level))[0]:+.2f} ({len(x)} plateaus).", ""]
    # per game, binding player
    piv = dr[dr.binding].pivot_table(index="game", columns="scale",
                                     values=["cos", "rand_d_median", "cos_perp", "drift_in_hull", "cos_err", "cos_lvl",
                                             "cos_ctrl", "near_share", "ctrl_share"])
    out += ["**Per game, binding player** (scale 1; the last two columns are the copy)", "",
            "| Game | Hull dim | Plateau | |cos(drift, d)| | Random | Control | Inside the hull | |cos| off the hull | "
            "|cos(error, d)| | |cos(drift, d_level)| | Near-flat share | Control share | |cos| (copy) | Random (copy) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    meta = dr[dr.binding].drop_duplicates("game").set_index("game")
    meta1 = dr[dr.binding & (dr.scale == "1")].set_index("game")
    for g in piv.index:
        def cell(v, sc):
            try:
                val = piv.loc[g, (v, sc)]
                return "-" if pd.isna(val) else f"{val:.2f}"
            except KeyError:
                return "-"
        plat = f"{int(meta1.loc[g, 't1'])}-{int(meta1.loc[g, 't2'])}" if g in meta1.index else "-"
        out.append(f"| `{g}` | {int(meta.loc[g, 'hull_dim'])} | {plat} | {cell('cos', '1')} | {cell('rand_d_median', '1')} | "
                   f"{cell('cos_ctrl', '1')} | {cell('drift_in_hull', '1')} | {cell('cos_perp', '1')} | {cell('cos_err', '1')} | "
                   f"{cell('cos_lvl', '1')} | {cell('near_share', '1')} | {cell('ctrl_share', '1')} | "
                   f"{cell('cos', '1.0000000001')} | {cell('rand_d_median', '1.0000000001')} |")
    out.append("")
    return res


if __name__ == "__main__":
    main()
