"""Topic 15: sensitive games, all-or-nothing outcomes and heavy-tailed solve times

    python analysis/t15_sensitive.py          (writes results/t15-tables.md)
    python analysis/t15_sensitive.py controls (writes results/t15-controls.csv: the
                                               control choice, made before any run)

Reads experiments/t15_sensitive.py's results/t15-ens.csv (the 30 variants on the sensitive
seven and seven controls, 6 on leduc:ranks=9+mistake:10:0.5), t15-mixed.csv (10
variants on the 192 at 6,144) and t15-cycle.csv (per-infoset g at 5,000 under UCF on the 69
stalled games), and topic 03's results/t03-runs.csv (margins at z).

Definitions, fixed before the runs finished:
- score: log10 of the lower NashConv of the answer and the last iterate, floored at -15.
- P1: a game's runs end near the floor if within 1 order of the game's lowest score, and
  that lowest score is -12 or below (a floor mode exists); near the plateau if within 1
  order of its highest score. Bimodal: at least 80% near one end or the other, the ends
  at least 2 orders apart, and at least 3 runs (10%) near each. Unimodal under 1 order:
  highest minus lowest below 1.
- P2: T = the first checkpoint (2^(1/24) apart, all runs) with NashConv below 1e-12;
  censored (T > 150,000) where a run reaches 150,000 without. Percentiles as order
  statistics (the 3rd and 27th of 30), censored runs sorting last; a ratio whose 90th is
  censored is a lower bound, and undefined if the 10th is.
- P4: Luby's schedule 1, 1, 2, 1, 1, 2, 4, ... units of u iterations, a fresh variant per
  segment (drawn without replacement, 2,000 random orders), answer the best segment's
  score. A segment of variant v with budget b scores what v's logged run scored at
  checkpoint b (budgets are powers of 2, all checkpoints: the run is deterministic and
  doesn't depend on its budget, so this is what a separate run of b would report). Total
  work 49,152 = 3 x 2^14 for u = 2^10 ... 2^13 (u = 2^12, 12 units, fixed in advance), against
  one run of UCF (variant 0) at 49,152, and against a random variant's single run
  (the mean over variants). Also at twice that total (98,304, u = 2^12 ... 2^14; the single
  runs there read at their last checkpoint at or below 98,304, up to 3% short). On the 192: total 6,144 = 3 x 2^11, u = 512 (fixed) and 1,024.
- P5: an infoset is near the threshold at a pass if g > 0 and |g - 2/(1 + 2 theta)| is at
  most 20% of the threshold; per infoset, its share of the window's 10 passes after
  iteration 5,000; the count is the number of infosets near on at least half of them.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
# the driver has this file's name, so load it by path
_spec = importlib.util.spec_from_file_location("t15_driver", ROOT / "experiments" / "t15_sensitive.py")
t15 = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(ROOT / "experiments"))
_spec.loader.exec_module(t15)

FLOOR = -15.0
SOLVED = 1e-12
LUBY_TOTAL, MIXED_TOTAL = 49_152, 6_144
CAP = 150_000
ORDERS = 2000
PACKED = ["t15-ens.csv", "t15-mixed.csv", "t15-cycle.csv", "t15-controls.csv", "t15-runs.csv", "t15-luby.csv"]


def csv(name):
    path = RESULTS / name
    if path.exists():
        return pd.read_csv(path)
    if Path(f"{path}.gz").exists():
        return pd.read_csv(f"{path}.gz")
    return None


def controls():
    """the 69 stalled games' scores at 50,000 under the 14 gainp-family rules of E16-T14"""
    fs = ["e16-long", "e17-long", "e18-long", "e18-uc-long", "e19-long", "e19-free-long", "t14-stalled-grow",
          "t14-stalled-grow2", "t14-stalled-sym"]
    d = pd.concat([csv(f"{f}.csv") for f in fs])
    d = d[d.steps <= 50_005]
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    last = last[last.steps >= 49_990]
    last = last.assign(s=np.log10(np.minimum(last.nash_conv, last.nash_conv_last).clip(lower=10 ** FLOOR)))
    p = last.pivot_table(index="game", columns="rule", values="s")
    ucf = t15.variants()[0][5]
    r = pd.DataFrame({"rules": p.count(axis=1), "lowest": p.min(axis=1), "highest": p.max(axis=1), "ucf": p[ucf]})
    r["spread"] = r.highest - r.lowest
    r["role"] = ["sensitive" if g in t15.SENSITIVE else "control" if g in t15.CONTROLS else "" for g in r.index]
    return r


def read_runs():
    """one row per ensemble run: game, variant, score at 50,000 and 49,152, T, censored"""
    d = csv("t15-ens.csv")
    names = {v[5]: v[0] for v in t15.variants()}
    d["variant"] = d.rule.map(names)
    d["nc"] = np.minimum(d.nash_conv, d.nash_conv_last)
    rows = []
    for (game, v), x in d.groupby(["game", "variant"]):
        x = x.sort_values("steps")
        at = lambda n: x.loc[(x.steps - n).abs() <= 5, "nc"]  # noqa: E731
        # the timing run went to 200,000: censor it at the others' 150,000
        hit = x[(x.nc < SOLVED) & (x.steps <= CAP + 5)]
        rows.append(dict(game=game, variant=v, s50=np.log10(max(at(50_000).iloc[-1], 10 ** FLOOR)),
                         s49=np.log10(max(at(LUBY_TOTAL).iloc[-1], 10 ** FLOOR)),
                         t_hit=hit.steps.iloc[0] if len(hit) else np.nan, end=min(x.steps.max(), CAP), censored=not len(hit),
                         seconds=x.seconds.max(), seconds50=x.loc[x.steps <= 50_005, "seconds"].max()))
    r = pd.DataFrame(rows)
    r["group"] = ["sensitive" if g in t15.SENSITIVE else "control" if g in t15.CONTROLS else "extra" for g in r.game]
    return r


def p1(r):
    out = []
    for game, x in r.groupby("game"):
        s = x.s50.to_numpy()
        lo, hi = s.min(), s.max()
        near_lo = (s <= lo + 1) if lo <= -12 else np.zeros(len(s), bool)
        near_hi = s >= hi - 1
        near = near_lo | near_hi
        bimodal = near.mean() >= 0.8 and hi - lo >= 2 and near_lo.sum() >= 3 and near_hi.sum() >= 3
        # the widest gap in the sorted scores, as a second look at the shape
        ss = np.sort(s)
        gaps = np.diff(ss)
        out.append(dict(game=game, group=x.group.iloc[0], runs=len(s), lowest=lo, highest=hi, spread=hi - lo,
                        median=np.median(s), near_floor=int(near_lo.sum()), near_plateau=int((near_hi & ~near_lo).sum()),
                        between=int((~near).sum()), near_share=near.mean(), widest_gap=gaps.max() if len(gaps) else 0,
                        gap_at=ss[gaps.argmax()] if len(gaps) else np.nan, bimodal=bimodal, unimodal_1=hi - lo < 1))
    return pd.DataFrame(out)


def order_stat(t, q):
    """the ceil(q n)-th smallest, censored (nan) last"""
    t = np.sort(np.where(np.isnan(t), np.inf, t))
    return t[int(np.ceil(q * len(t))) - 1]


def p2(r):
    out = []
    for game, x in r.groupby("game"):
        t = x.t_hit.to_numpy(float)
        lo, hi = order_stat(t, 0.1), order_stat(t, 0.9)
        cap = x.end.max()
        ratio = hi / lo if np.isfinite(hi) and np.isfinite(lo) else np.nan
        bound = cap / lo if not np.isfinite(hi) and np.isfinite(lo) else np.nan
        out.append(dict(game=game, group=x.group.iloc[0], runs=len(t), solved=int(np.isfinite(t).sum()),
                        solved_by_50k=int((t <= 50_005).sum()), t10=lo, t50=order_stat(t, 0.5), t90=hi, ratio=ratio,
                        ratio_at_least=bound, t_min=np.nanmin(t) if np.isfinite(t).any() else np.nan,
                        t_max=np.nanmax(t) if np.isfinite(t).any() else np.nan))
    return pd.DataFrame(out)


def p3():
    t = csv("t03-runs.csv")
    t = t[t.rule == "pdcfr+"].set_index("game")
    t["group"] = ["sensitive" if g in t15.SENSITIVE else "other" for g in t.index]
    return t[["group", "sequences", "converged", "delta", "delta_a", "delta_b", "t_settle"]]


def auc(pos, neg):
    """P(a positive scores above a negative), ties half"""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def luby(n):
    """the first n terms of Luby's sequence"""
    out = []
    for i in range(1, n + 1):
        k = 1
        while (1 << k) - 1 < i:
            k += 1
        while (1 << k) - 1 != i:
            i -= (1 << (k - 1)) - 1
            k = 1
            while (1 << k) - 1 < i:
                k += 1
        out.append(1 << (k - 1))
    return out


def schedule(u, total):
    seq, used = [], 0
    for term in luby(64):
        if used + term * u > total:
            break
        seq.append(term * u)
        used += term * u
    assert used == total, (u, total, used)
    return seq


def curves(d, games):
    """{game: {variant: (steps, nc)}}"""
    names = {v[5]: v[0] for v in t15.variants()}
    d = d[d.game.isin(games)].copy()
    d["variant"] = d.rule.map(names)
    d["nc"] = np.minimum(d.nash_conv, d.nash_conv_last)
    out = {}
    for (game, v), x in d.groupby(["game", "variant"]):
        x = x.sort_values("steps")
        out.setdefault(game, {})[v] = (x.steps.to_numpy(), x.nc.to_numpy())
    return out


def value_at(curve, b, exact=True):
    """the score a run of budget b reports: its checkpoint at b (within a restart's few
    checks); past a run that stopped below 1e-12, its last value"""
    steps, nc = curve
    hit = np.nonzero(np.abs(steps - b) <= 5)[0]
    if len(hit):
        return np.log10(max(nc[hit[0]], 10 ** FLOOR))
    if b > steps[-1] and nc[-1] < SOLVED:
        return np.log10(max(nc[-1], 10 ** FLOOR))
    if not exact and b <= steps[-1]:
        # the last checkpoint at or below b (within 2^(1/24), 3%)
        return np.log10(max(nc[np.nonzero(steps <= b)[0][-1]], 10 ** FLOOR))
    raise KeyError(b)


def luby_game(cv, u, total, rng, pool=None):
    """mean and median over random orders of Luby's log10 score, and the variants' single
    runs at the total (UCF's and their mean)"""
    seq = schedule(u, total)
    vs = sorted(cv) if pool is None else [v for v in sorted(cv) if v in pool]
    assert len(seq) <= len(vs), (u, len(seq), len(vs))
    table = {v: [value_at(cv[v], b) for b in seq] for v in vs}
    scores = []
    for _ in range(ORDERS):
        order = rng.permutation(vs)[:len(seq)]
        scores.append(min(table[v][j] for j, v in enumerate(order)))
    singles = np.array([value_at(cv[v], total, exact=False) for v in vs])
    return dict(segments=len(seq), luby_mean=float(np.mean(scores)), luby_median=float(np.median(scores)),
                luby_floor_share=float(np.mean(np.array(scores) <= -12)), ucf=float(value_at(cv[0], total, exact=False)),
                single_mean=float(singles.mean()), single_floor_share=float(np.mean(singles <= -12)))


def p4(ens, mixed):
    rng = np.random.default_rng(15)
    rows = []
    cv = curves(ens, t15.SENSITIVE + t15.CONTROLS + [t15.R9M])
    for game, c in cv.items():
        group = "sensitive" if game in t15.SENSITIVE else "control" if game in t15.CONTROLS else "extra"
        for u in [2 ** 10, 2 ** 11, 2 ** 12, 2 ** 13]:
            if len(schedule(u, LUBY_TOTAL)) <= len(c):
                rows.append(dict(set=group, game=game, total=LUBY_TOTAL, u=u, **luby_game(c, u, LUBY_TOTAL, rng)))
        # twice the total, from the runs extended to 150,000 (runs that stopped below 1e-12
        # keep their last score)
        for u in [2 ** 12, 2 ** 13, 2 ** 14]:
            if len(schedule(u, 2 * LUBY_TOTAL)) <= len(c):
                rows.append(dict(set=group, game=game, total=2 * LUBY_TOTAL, u=u, **luby_game(c, u, 2 * LUBY_TOTAL, rng)))
    if mixed is not None:
        games = sorted(e5_mixed())
        a, _ = halves(games)
        cm = curves(mixed, games)
        for game, c in cm.items():
            for u in [512, 1024]:
                if len(schedule(u, MIXED_TOTAL)) > len(c):
                    continue
                rows.append(dict(set="half A" if game in a else "half B", game=game, total=MIXED_TOTAL, u=u,
                                 **luby_game(c, u, MIXED_TOTAL, rng)))
    return pd.DataFrame(rows)


def halves(games):
    """E9's split, as analysis/e10.py's halves() (the driver's path shadows that module)"""
    import random
    shuffled = sorted(games)
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def e5_mixed():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    d = t.groupby("game").agg(degenerate=("degenerate", "first"))
    return list(d.index[~d.degenerate.astype(bool)])


def p5():
    c = csv("t15-cycle.csv")
    if c is None:
        return None
    c = c.assign(near=c.near_share >= 0.5, live=c.g > 0)
    per = c.groupby("game").agg(infosets=("infoset", "size"), live=("live", "sum"), near=("near", "sum"),
                                near_any=("near_share", lambda s: int((s > 0).sum())), g_median=("g", "median")).reset_index()
    per["near_share"] = per.near / per.infosets
    per["sensitive"] = per.game.isin(t15.SENSITIVE)
    return per


def partial(x, y, z):
    """Spearman partial correlation of x and y given z"""
    from scipy.stats import rankdata
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def fmt(x, digits=2):
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if np.isfinite(x) and float(x).is_integer() and abs(x) >= 100:
        return f"{int(x):,}"
    if np.isinf(x):
        return ">cap"
    if x != 0 and abs(x) < 0.01:
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def table(df, cols, header=None):
    out = ["| " + " | ".join(header or cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c]) if c != "game" else f"`{r[c]}`" for c in cols) + " |")
    return out


def main():
    if sys.argv[1:] == ["controls"]:
        controls().round(3).to_csv(RESULTS / "t15-controls.csv")
        return
    out = ["# Topic 15 tables", "", "Written by `analysis/t15_sensitive.py`. " + " ".join(__doc__.split("\n\n", 2)[2].split()), ""]
    c = csv("t15-controls.csv")
    if c is not None:
        c = c.rename(columns={c.columns[0]: "game"})
        out += ["## The stalled games across the 14 gainp-family rules (50,000)", "",
                f"{int((c.spread >= 3).sum())} of the {len(c)} stalled games move by 3 orders or more across these rules, "
                f"{int((c.spread >= 1).sum())} by 1 or more.", ""]
        out += table(c[c.role.fillna("") != ""].sort_values(["role", "game"]), ["game", "role", "rules", "lowest", "highest", "spread", "ucf"])
        out += [""]
    ens = csv("t15-ens.csv")
    if ens is not None:
        r = read_runs()
        r.to_csv(RESULTS / "t15-runs.csv", index=False)
        out += ["## Cost", "", f"Ensemble: {len(r)} runs, {r.seconds.sum() / 3600:.2f} core-hours of solving "
                f"({r.seconds50.sum() / 3600:.2f} to 50,000).", ""]
        a = a1 = p1(r)
        out += ["## P1: scores at 50,000 across the variants", ""]
        out += table(a.sort_values(["group", "game"]), ["game", "group", "runs", "lowest", "median", "highest", "spread", "near_floor",
                                                         "near_plateau", "between", "near_share", "widest_gap", "gap_at", "bimodal", "unimodal_1"])
        for gname in ["sensitive", "control"]:
            x = a[a.group == gname]
            out += ["", f"- {gname}: bimodal on {int(x.bimodal.sum())} of {len(x)}; spread under 1 order on {int(x.unimodal_1.sum())}."]
        out += ["", "Scores per variant (rows: variants; 0 is UCF):", ""]
        piv = r.pivot_table(index="variant", columns="game", values="s50")
        out += ["| v | " + " | ".join(f"`{g}`" for g in piv.columns) + " |", "|" + "---|" * (len(piv.columns) + 1)]
        for v, row in piv.iterrows():
            out.append(f"| {v} | " + " | ".join(fmt(x, 1) for x in row) + " |")
        b = p2(r)
        out += ["", "## P2: first checkpoint below 1e-12 (to 150,000)", ""]
        out += table(b.sort_values(["group", "game"]), ["game", "group", "runs", "solved", "solved_by_50k", "t_min", "t10", "t50", "t90", "t_max",
                                                         "ratio", "ratio_at_least"])
        out += ["", "Solve times per variant (– censored):", ""]
        piv = r.pivot(index="variant", columns="game", values="t_hit")
        out += ["| v | " + " | ".join(f"`{g}`" for g in piv.columns) + " |", "|" + "---|" * (len(piv.columns) + 1)]
        for v, row in piv.iterrows():
            out.append(f"| {v} | " + " | ".join(fmt(x) for x in row) + " |")
        out += [""]
        mixed = csv("t15-mixed.csv")
        lb = p4(ens, mixed)
        lb.to_csv(RESULTS / "t15-luby.csv", index=False)
        out += ["## P4: Luby's schedule over variants against one run", "",
                "Differences are log10 (Luby minus one run); the geometric-mean ratio is 10 to the mean difference.", ""]
        out += ["| Set | Total | u | Segments | Games | Luby − UCF (gm ratio) | Luby − mean single | Luby at -12 or below | UCF at -12 or below | Singles at -12 or below |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for (s, total, u), x in lb.groupby(["set", "total", "u"]):
            d1, d2 = (x.luby_mean - x.ucf).mean(), (x.luby_mean - x.single_mean).mean()
            out.append(f"| {s} | {total:,} | {u:,} | {x.segments.iloc[0]} | {len(x)} | {10 ** d1:.3g} | {10 ** d2:.3g} | "
                       f"{x.luby_floor_share.mean():.0%} | {(x.ucf <= -12).mean():.0%} | {x.single_floor_share.mean():.0%} |")
        out += ["", "Per game (sensitive, control and extra; mean log10 over orders):", ""]
        y = lb[lb.set.isin(["sensitive", "control", "extra"])]
        out += table(y.sort_values(["set", "game", "total", "u"]), ["game", "set", "total", "u", "luby_mean", "luby_median", "ucf", "single_mean",
                                                                   "luby_floor_share", "single_floor_share"])
        out += [""]
    m = p3()
    out += ["## P3: margins at z (topic 03, the 58 LP-solvable stalled games)", ""]
    for col in ["delta", "delta_a", "delta_b"]:
        s, o = m.loc[m.group == "sensitive", col], m.loc[m.group == "other", col]
        s, o = s[np.isfinite(s)], o[np.isfinite(o)]
        out.append(f"- {col}: sensitive median {s.median():.3g} (n {len(s)}), others {o.median():.3g} (n {len(o)}), ratio "
                   f"{o.median() / s.median():.3g}; AUC (sensitive smaller) {auc(-np.log10(s), -np.log10(o)):.2f}")
    out += ["", *table(m[m.group == "sensitive"].reset_index().rename(columns={"index": "game"}),
                       ["game", "sequences", "converged", "delta", "delta_a", "delta_b", "t_settle"]), ""]
    if c is not None:
        from scipy.stats import spearmanr
        j = m.join(c.set_index("game")[["spread"]])
        ld, lq = np.log10(j.delta), np.log10(j.sequences)
        big = j[j.sequences >= j.loc[j.group == "sensitive", "sequences"].min()]
        sb, ob = big.loc[big.group == "sensitive", "delta"], big.loc[big.group == "other", "delta"]
        ctl = j[j.index.isin(t15.CONTROLS)]
        out += ["Checks against size and against a graded sensitivity (the spread across the 14 rules, above):", "",
                f"- Spearman of log10 delta with the spread: {spearmanr(ld, j.spread)[0]:+.2f} (n {len(j)}); with log10 sequences "
                f"{spearmanr(ld, lq)[0]:+.2f}; the spread with log10 sequences {spearmanr(j.spread, lq)[0]:+.2f}; "
                f"delta with the spread, sequences partialled out (ranks): {partial(ld, j.spread, lq):+.2f}",
                f"- among the games at least as big as the smallest sensitive one ({len(big)}): medians {sb.median():.3g} and "
                f"{ob.median():.3g}, ratio {ob.median() / sb.median():.3g}",
                f"- the controls in the 58 ({len(ctl)}; duel:seed=49 is too big): median delta {ctl.delta.median():.3g}",
                f"- the other stalled games moving by 3 orders or more across the 14 rules ({int((j[j.group == 'other'].spread >= 3).sum())}): "
                f"median {j[(j.group == 'other') & (j.spread >= 3)].delta.median():.3g}; under 1 order "
                f"({int((j[j.group == 'other'].spread < 1).sum())}): {j[(j.group == 'other') & (j.spread < 1)].delta.median():.3g}", ""]
        if ens is not None:
            e = a1.set_index("game")[["spread", "near_floor", "between"]].rename(columns={"spread": "ens_spread"})
            k = j.join(e, how="inner").reset_index().rename(columns={"index": "game"})
            out += ["The ensemble's games in the 58, with the spread of their 30 scores at 50,000:", "",
                    *table(k.sort_values("delta"), ["game", "group", "delta", "delta_a", "delta_b", "spread", "ens_spread", "near_floor", "between"]),
                    "", f"- Spearman of log10 delta with the ensemble's spread (n {len(k)}): {spearmanr(np.log10(k.delta), k.ens_spread)[0]:+.2f}", ""]
    q = p5()
    if q is not None:
        s, o = q[q.sensitive], q[~q.sensitive]
        out += ["## P5: infosets near the cycle threshold at 5,000 (UCF)", ""]
        for col in ["near", "near_share", "near_any", "live"]:
            out.append(f"- {col}: AUC {auc(s[col], o[col]):.2f} (sensitive median {s[col].median():.3g}, others {o[col].median():.3g})")
        if c is not None:
            from scipy.stats import spearmanr
            j = q.merge(c[["game", "spread"]], on="game")
            moving = j.spread >= 3
            out += ["", f"Against the graded label (the spread across the 14 rules, {int(moving.sum())} of {len(j)} games moving by 3 "
                    "orders or more):", ""]
            for col in ["near", "near_share"]:
                out.append(f"- {col}: Spearman with the spread {spearmanr(j[col], j.spread)[0]:+.2f}; AUC for spread >= 3 "
                           f"{auc(j.loc[moving, col], j.loc[~moving, col]):.2f}")
        out += ["", *table(q.sort_values("near", ascending=False).head(20), ["game", "sensitive", "infosets", "live", "near", "near_any",
                                                                            "near_share", "g_median"]), ""]
        out += ["The sensitive seven:", "", *table(q[q.sensitive], ["game", "infosets", "live", "near", "near_any", "near_share", "g_median"]), ""]
    (RESULTS / "t15-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "t15-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
