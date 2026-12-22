"""Topic 22's tables: results/t22-tables.md, from the results/t22-*.csv.gz files alone

    python analysis/t22_tables.py            write the file
    python analysis/t22_tables.py tune       print the choice on half A (used before the test runs)
    python analysis/t22_tables.py drift      print the choice of the drift steps' constants

"Exact" is NashConv at most 1e-12 of the payoff range in the full game. A game succeeds if at least 3 of its 5 rounding copies do.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
EXACT = 1e-12
F03 = None


def read(name):
    f = RESULTS / f"t22-{name}.csv.gz"
    if not f.exists():
        return None
    d = pd.read_csv(f, low_memory=False)
    if "copy" in d:
        d["copy"] = d["copy"].astype(str).replace({"1.0": "1"})
    return d


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def e(x):
    return "–" if x is None or not np.isfinite(x) else f"{x:.1e}"


def pct(x):
    return "–" if not np.isfinite(x) else f"{100 * x:.0f}%"


def meta():
    """Per game: half, UCF's median work to 1e-13"""
    s = read("starts")
    m = s.groupby("game").agg(half=("half", "first"), work=("median_converged_work", "first"))
    m["work"] = pd.to_numeric(m.work, errors="coerce").fillna(np.inf)
    return m


def majority(x):
    """x: a bool per copy"""
    return x.sum() * 2 > len(x)


# ---------------------------------------------------------------- the choice on half A


def tune_text():
    d, s = read("tune"), read("tune-sides")
    m = meta()
    out = ["## The choice on half A", ""]
    if d is None:
        return out + ["(no data)", ""]
    d["ok5"] = d.exact & (d.rounds <= 5)
    d["share"] = d.seqs_sum / d.sequences
    hard = d.game.map(m.work) > 5000
    key = ["reader", "tau", "rule", "fill"]
    g = d[hard].groupby(key).agg(ok5=("ok5", "mean"), ok0=("nc_first", lambda x: (x <= EXACT).mean()), rounds=("rounds", "median"))
    g["work"] = d.groupby(key).share.apply(gm)
    g["ok5_all"] = d.groupby(key).ok5.mean()
    g = g.reset_index()
    best = g.ok5.max()
    g["near"] = g.ok5 >= best - 0.02
    g = g.sort_values(["near", "work"], ascending=[False, True])
    pick = g.iloc[0]
    n = d[hard].groupby(["game", "copy"]).ngroups
    out += [f"{len(g)} combinations of the LP loop, from UCF at 5,000. `Within 5`: share of the {n} runs (13 unsolved games of half A, 5 copies) that are exact "
            "after at most five rounds of repair; `first`: share exact at the first solve; `work`: sequences summed over the solves, over the game's, "
            "geometric mean over half A's 29 games. Best share " + f"{best:.3f}; within 0.02 of it, the least work wins.", ""]
    rows = [[r.reader, f"{r.tau:g}", r.rule, r.fill, f"{r.ok5:.3f}", f"{r.ok0:.3f}", f"{r.rounds:g}", f"{r.work:.2f}", f"{r.ok5_all:.3f}"] for r in g.head(12).itertuples()]
    rows += [["...", "", "", "", "", "", "", "", ""]] + [[r.reader, f"{r.tau:g}", r.rule, r.fill, f"{r.ok5:.3f}", f"{r.ok0:.3f}", f"{r.rounds:g}", f"{r.work:.2f}", f"{r.ok5_all:.3f}"]
                                                          for r in g.sort_values("ok5").head(3).itertuples()]
    out += table(rows, ["Reader", "Threshold", "Repair", "Fill", "Within 5", "First", "Median rounds", "Work", "Within 5, all 29"])
    out += [f"Chosen: `{pick.reader} {pick.tau:g} {pick.rule} {pick.fill}`. Exact at the first solve: {g.ok0.min():.3f} to {g.ok0.max():.3f} over all combinations.", ""]
    s["ok"] = s.nc_nearest <= EXACT
    s["hold"] = (s.gap_p1 <= EXACT) & (s.gap_p2 <= EXACT)
    hard = s.game.map(m.work) > 5000
    full = d.groupby("game").sequences.first()
    s["share"] = s.set_seqs / s.game.map(full)
    h = s[hard].groupby(["reader", "tau"]).agg(ok=("ok", "mean"), hold=("hold", "mean"))
    h["size"] = s.groupby(["reader", "tau"]).share.apply(gm)
    h["ok_all"] = s.groupby(["reader", "tau"]).ok.mean()
    h = h.reset_index().sort_values(["ok", "size"], ascending=[False, True])
    out += ["The nearest point (no repair), and whether both players' sets hold an equilibrium strategy, on the same runs:", ""]
    out += table([[r.reader, f"{r.tau:g}", f"{r.ok:.3f}", f"{r.hold:.3f}", f"{r.size:.3f}", f"{r.ok_all:.3f}"] for r in h.itertuples()],
                 ["Reader", "Threshold", "Nearest exact", "Both sets hold", "Set / game", "Nearest exact, all 29"])
    out += [f"Chosen: `{h.iloc[0].reader} {h.iloc[0].tau:g}`.", ""]
    return out


# ---------------------------------------------------------------- P1, P2, P3 on the 58


STARTS = ["ucf1000", "ucf5000", "ucf20000", "cfr100-average", "cfr100-last", "cfr1000-average", "cfr1000-last", "cfr5000-average", "cfr5000-last",
          "cfr20000-average", "cfr20000-last", "oracle", "oracle-best", "random", "full"]


def loops():
    d, m = read("loops"), meta()
    d["work_ucf"] = d.game.map(m.work)
    d["first"] = d.nc_first <= EXACT
    d["ok5"] = d.exact & (d.rounds <= 5)
    d["share_first"] = d.seqs_first / d.sequences
    d["size_ok"] = d.seqs_max <= 1.25 * d.support_end
    d["total"] = d.seqs_sum / d.sequences
    return d


def sets(d, T):
    """The game sets a row of P1's table is about"""
    hard = d.work_ucf > T
    return [("all", d.work_ucf > -1), (f"unsolved at {T:,}", hard), ("unsolved, half A", hard & (d.half == "A")), ("unsolved, half B", hard & (d.half == "B"))]


def count(x, col):
    """Games where most copies have it, where every copy has it; runs"""
    g = x.groupby("game")[col]
    return f"{int(g.apply(majority).sum())}", f"{int(g.apply(lambda v: v.all()).sum())}", f"{x[col].mean() * 100:.0f}%"


def p1_text():
    d = loops()
    s = read("sides")
    s["work_ucf"] = s.game.map(meta().work)
    s["nearest"] = s.nc_nearest <= EXACT
    s["hold"] = (s.gap_p1 <= EXACT) & (s.gap_p2 <= EXACT)
    j = d.merge(s[["game", "start", "copy", "nearest", "hold"]], on=["game", "start", "copy"], how="left")
    j["either"] = j["first"] | (j.nearest == True)  # noqa: E712
    out = ["## P1, P2: the loop from UCF's support", "",
           "Games of each set that are exact (NashConv at most 1e-12 of the range in the full game), counted as `most copies / every copy (share of single runs)`. `Within 5`: after at most five "
           "rounds of adding violated actions. `First`: at the first solve. `Holds`: both players' starting sets hold an equilibrium strategy. `Nearest`: the point nearest to the run on its "
           "support, no repair. `Either`: first LP or nearest point. At 20,000 only the games unsolved there were run.", ""]
    rows = []
    for T in (1000, 5000, 20000):
        x = j[j.start == f"ucf{T}"]
        for name, sel in sets(x, T):
            if T == 20000 and name == "all":
                continue
            y = x[sel]
            c = [count(y, k) for k in ("ok5", "first", "hold", "nearest", "either")]
            rows.append([f"{T:,}", name, y.game.nunique()] + [f"{a} / {b} ({r})" for a, b, r in c] + [int(y.rounds.max())])
    out += table(rows, ["UCF at", "Games", "n", "Within 5", "First", "Holds", "Nearest", "Either", "Most rounds"])
    x = j[j.start == "ucf5000"]
    fail = x[(x.work_ucf > 5000) & ~x["first"]]
    fg = x[(x.work_ucf > 5000)].groupby("game").agg(first=("first", majority), hold=("hold", majority))
    ff = fg[~fg["first"]]
    out += ["**P5.** On the games unsolved at 5,000, the first solves that fail: " + f"{len(fail)} of {int((x.work_ucf > 5000).sum())} runs, and in {int(fail.hold.sum())} of them "
            f"({100 * fail.hold.mean():.0f}%) both sets hold an equilibrium strategy. By game (most copies): {len(ff)} fail, {int(ff.hold.sum())} of them with both sets holding one.", ""]
    y = s[(s.start == "ucf5000")].copy()
    y["pair"] = y.nc_one_sided <= EXACT
    y["size"] = y.seqs_one_sided / y.game.map(d.groupby("game").sequences.first())
    h = y[y.work_ucf > 5000]
    out += [f"The one-sided solves (each player held to its set, the opponent free; two LPs) give an exact pair on {int(y.groupby('game').pair.apply(majority).sum())} of 58 games and {int(h.groupby('game').pair.apply(majority).sum())} "
            f"of the 24 from UCF at 5,000 ({h.pair.mean() * 100:.0f}% of the 24's runs, half B {int(h[h.half == 'B'].groupby('game').pair.apply(majority).sum())} of 11). The two LPs together have {y.groupby('game')['size'].median().median():.2f} times the game's sequences in the median.", ""]
    v = read("rounds")
    full = v[v.start == "full"].set_index("game").value
    r0 = v[(v.start == "ucf5000") & (v["round"] == 0)].copy()
    r0["gap"] = (r0.value - r0.game.map(full)).abs()
    r0["hard"] = r0.game.map(meta().work) > 5000
    out += [f"The restricted game's *value* equals the game's (within 1e-12) at the first solve in {int((r0.gap <= EXACT).sum())} of {len(r0)} runs ({int((r0[r0.hard].gap <= EXACT).sum())} of "
            f"{int(r0.hard.sum())} on the unsolved games), and the solution is exact in {int((r0.nc <= EXACT).sum())} ({int((r0[r0.hard].nc <= EXACT).sum())}). Where the value is right and the "
            f"solution is not, its NashConv has a median of {r0[(r0.gap <= EXACT) & (r0.nc > EXACT)].nc.median():.1e}.", ""]
    out += ["### Sizes (from UCF at 5,000)", "", "Sequences in the LP over the game's (first and last solve), over the final strategies' support, and the size condition (every LP at most 1.25 times that support).", ""]
    rows = []
    for name, sel in sets(x, 5000):
        y = x[sel].groupby("game").agg(a=("share_first", "median"), sf=("seqs_end", "median"), n=("sequences", "first"), sup=("support_end", "median"), so=("size_ok", majority),
                                       mx=("seqs_max", "median"), ok=("ok5", majority), first=("first", majority))
        big = y["sup"] / y.n > 0.8
        rows.append([name, len(y), f"{y.a.median():.2f} ({y.a.min():.2f} to {y.a.max():.2f})", f"{(y.sf / y.n).median():.2f}", f"{(y['sup'] / y.n).median():.2f}", f"{(y.mx / y['sup']).median():.2f} (max {(y.mx / y['sup']).max():.2f})",
                     int((~y.so).sum()), f"{int((y.ok & y.so).sum())}", f"{int((y['first'] & y.so).sum())}", f"{int(big.sum())} ({int((big & y.ok).sum())})"])
    out += table(rows, ["Games", "n", "First LP / game", "Last LP / game", "Final support / game", "Largest LP / final support", "Break the size condition", "Within 5 and size kept", "First and size kept",
                        "Support above 80% (exact)"])
    f9 = pd.read_csv(RESULTS / "f09-restricted.csv.gz")
    known = (f9.support_p1 + f9.support_p2).groupby(f9.game).first()
    y = x.groupby("game").set_first.median()
    r = (y / known).dropna()
    out += [f"Against the settled support where topic 09 or 03 recorded one ({len(r)} games): UCF's set at 5,000 has {r.median():.2f} times its sequences in the median ({r.min():.2f} to {r.max():.2f}).", ""]
    # per game, the 24
    rows = []
    for g, y in x[x.work_ucf > 5000].groupby("game"):
        rows.append([f"`{g}`", y.half.iloc[0], int(y.sequences.iloc[0]), e(y.nc_start.median()), int(y.seqs_first.median()), int(y.seqs_end.median()), int(y.support_end.median()),
                     f"{y.rounds.median():g} ({y.rounds.min()} to {y.rounds.max()})", int(y["first"].sum()), int(y.hold.sum()), int(y.nearest.sum())])
    out += ["Per game, the 24 (five copies; medians, and counts of copies):", ""]
    out += table(rows, ["Game", "Half", "Sequences", "NashConv at 5,000", "First LP", "Last LP", "Final support", "Rounds", "First exact", "Both hold", "Nearest exact"])
    return out


def p3_text():
    d = loops()
    out = ["## P3: does the start matter?", "",
           "Medians over games (UCF: the median copy; random: the median of five sets). `Total`: sequences summed over the solves, over the game's sequences (the full LP is 1).", ""]
    per = d.groupby(["start", "game"]).agg(rounds=("rounds", "median"), total=("total", "median"), first=("first", majority), share=("share_first", "median"), wall=("wall_s", "median"),
                                           cfr=("cfr_s", "median"), half=("half", "first"), w=("work_ucf", "first"), nnz=("nnz_sum", "median")).reset_index()
    rows = []
    for st in STARTS:
        x = per[per.start == st]
        if not len(x):
            continue
        h, b = x[x.w > 5000], x[(x.w > 5000) & (x.half == "B")]
        z = d[d.start == st]
        rows.append([f"`{st}`", len(x), f"{z['first'].mean() * 100:.0f}%", f"{z.ok5.mean() * 100:.0f}%", f"{x.share.median():.2f}", f"{x.rounds.median():g}", f"{h.rounds.median():g}", f"{b.rounds.median():g}", f"{x.total.median():.2f}", f"{h.total.median():.2f}", f"{b.total.median():.2f}",
                     f"{x.wall.median() * 1e3:.1f}", f"{x.wall.sum():.2f}", f"{x.cfr.sum():.1f}"])
    out += table(rows, ["Start", "Games", "First solve exact (runs)", "Within 5 (runs)", "First LP / game", "Rounds, all", "the 24", "24, half B", "Total, all", "the 24", "24, half B", "Solves, ms (median)", "Solves, s (sum)", "CFR before, s (sum)"])
    p = per.pivot(index="game", columns="start", values="total")
    q = per.pivot(index="game", columns="start", values="rounds")
    m = meta()
    rows = []
    for name, idx in (("all 58", p.index), ("the 24", m.index[m.work > 5000]), ("24, half A", m.index[(m.work > 5000) & (m.half == "A")]), ("24, half B", m.index[(m.work > 5000) & (m.half == "B")])):
        r = []
        for other in ("oracle", "oracle-best", "random", "cfr100-average", "cfr100-last", "full"):
            z = (p["ucf5000"] / p[other]).loc[idx]
            r.append(f"{z.median():.2f} ({z.quantile(0.25):.2f} to {z.quantile(0.75):.2f})")
        rows.append([name, len(idx)] + r)
    out += ["**P3a.** Total work from UCF at 5,000 over the total work from the other start, per game: median (quartiles).", ""]
    out += table(rows, ["Games", "n", "Double oracle", "Oracle, our repair", "Random, same size", "CFR 100, average", "CFR 100, last", "The full LP"])
    rows = []
    for name, idx in (("all 58", q.index), ("the 24", m.index[m.work > 5000])):
        for other in ("cfr100-average", "cfr100-last"):
            a, b = q["ucf5000"].loc[idx], q[other].loc[idx]
            rows.append([name, other, f"{a.median():g}", f"{b.median():g}", int((a <= b / 2).sum()), int((a < b).sum()), int((a > b).sum())])
    out += ["**P3** as worded, in rounds:", ""] + table(rows, ["Games", "Against", "UCF, median rounds", "Other, median rounds", "Games at half or less", "Fewer rounds", "More rounds"])
    out += ["Seconds: UCF's own solving time to 5,000 is the binary's; plain CFR's is this folder's Python engine.", ""]
    return out


def first_text():
    f, m = read("first"), meta()
    if f is None:
        return []
    u = pd.read_csv(RESULTS / "f03-ucf-runs.csv.gz", dtype={"copy": str})
    u = u[(u.rule == "ucf") & (u["copy"] == "1")].set_index("game")
    rows = []
    for g, x in f.groupby("game"):
        x = x.sort_values("passes").reset_index(drop=True)
        ok = (x.nc_nearest <= EXACT).values
        i = next((i for i in range(len(x) - 2) if ok[i:i + 3].all()), None)
        rows.append({"game": g, "half": m.half[g], "work": m.work[g], "ucf": u.converged[g], "first": x.passes[i] if i is not None else np.nan, "nc": x.nc[i] if i is not None else np.nan,
                     "any": x.passes[ok].min() if ok.any() else np.nan, "ms": x.seconds.median() * 1e3, "tried_to": x.passes.max()})
    r = pd.DataFrame(rows)
    # a run where the nearest point never works, or UCF never arrives, ranks last or first; the median does not depend on the values given
    r["ratio"] = r["first"].fillna(np.inf) / r.ucf.fillna(1e18)
    out = ["## How early is the nearest point exact? (P6)", "",
           "UCF, copy 1; passes, tried at 100, 125, 156, ... `Ratio`: the first of three exact tries in a row, over UCF's own arrival at 1e-13 (both in passes).", ""]
    tab = []
    for name, x in (("all 58", r), ("half A", r[r.half == "A"]), ("half B", r[r.half == "B"]), ("unsolved at 1,000", r[r.work > 1000]), ("unsolved at 5,000", r[r.work > 5000]),
                    ("unsolved at 5,000, half B", r[(r.work > 5000) & (r.half == "B")])):
        tab.append([name, len(x), f"{x['first'].median():.0f}", f"{x.ucf.median():.0f}", f"{x.ratio.median():.2f} ({x.ratio.quantile(0.25, interpolation='nearest'):.2f} to {x.ratio.quantile(0.75, interpolation='nearest'):.2f})",
                    int((x.ratio <= 0.5).sum()), int((x.ratio >= 0.8).sum()), int(x["first"].isna().sum()), e(x.nc.median()), f"{x.ms.median():.0f}"])
    out += table(tab, ["Games", "n", "First exact, median passes", "UCF to 1e-13", "Ratio, median (quartiles)", "At most 0.5", "0.8 or more", "Never", "UCF's NashConv there", "One try, ms"])
    # the clock of someone who stops at the first exact try: UCF's passes at the binary's speed plus every try so far
    sp = u.seconds / (u.iterations + u.checks)
    full = loops().query("start == 'full'").set_index("game").wall_s
    x = r[r["any"].notna()].copy()
    x["near_s"] = [q["any"] * sp[q.game] + f[(f.game == q.game) & (f.passes <= q["any"])].seconds.sum() for _, q in x.iterrows()]
    x["ucf_s"] = x.game.map(u.converged_work * sp)
    x["full_s"] = x.game.map(full)
    out += [f"Stopping at the *first* exact try (its NashConv certifies it): passes over UCF's own arrival {(r['any'].fillna(np.inf) / r.ucf.fillna(1e18)).median():.2f} in the median; seconds, UCF's passes and all tries counted, "
            f"{(x.near_s / x.ucf_s.fillna(np.inf)).median():.2f} of UCF's own seconds to 1e-13, and {(x.near_s / x.full_s).median():.0f} times the full LP's (faster than the full LP on {int((x.near_s < x.full_s).sum())} of {len(x)} games).", ""]
    never = r[r["first"].isna()]
    out += ["Never exact three times in a row: " + (", ".join(f"`{g}` (tried to {int(t):,}; exact {'never' if np.isnan(a) else f'once at {int(a):,}'})" for g, t, a in zip(never.game, never.tried_to, never["any"])) or "none")
            + ". UCF's copy 1 never reached 1e-13 on " + (", ".join(f"`{g}` (nearest point: {'never' if np.isnan(f0) else f'{f0:,.0f}'})" for g, f0 in zip(r[r.ucf.isna()].game, r[r.ucf.isna()]["first"])) or "none") + ".", ""]
    late = r[(r.ratio >= 0.8) & r["first"].notna()]
    out += ["Ratio 0.8 or more: " + ", ".join(f"`{g}` ({x:.2f})" for g, x in zip(late.game, late.ratio)) + ".", ""]
    return out


def weak_text():
    w, m = read("weak"), meta()
    w = w[w.start.isin(["ucf5000", "full"])]
    out = ["## Actions left with a gap of zero", "",
           "For each player, actions its final strategy does not play, at infosets both players' final strategies reach, that tie the best (gap at most 1e-11 of the range): the game's number, median copy. "
           "A face, or a missing strict complementarity.", ""]
    rows = []
    for st in ("ucf5000", "full"):
        x = w[w.start == st].groupby("game").agg(a=("weak_p1", "median"), b=("weak_p2", "median"), oa=("off_p1", "median"), ob=("off_p2", "median"))
        for name, idx in (("all 58", x.index), ("the 24", m.index[m.work > 5000])):
            y = x.loc[idx]
            rows.append([f"`{st}`", name, int(((y.a == 0) & (y.b == 0)).sum()), int(((y.a > 0) & (y.b == 0)).sum()), int(((y.a == 0) & (y.b > 0)).sum()), int(((y.a > 0) & (y.b > 0)).sum()),
                         f"{y.a.sum():.0f} of {y.oa.sum():.0f}", f"{y.b.sum():.0f} of {y.ob.sum():.0f}"])
    out += table(rows, ["Final strategies", "Games", "Neither", "Player 1's only", "Player 2's only", "Both players'", "Player 1's actions, summed", "Player 2's"])
    return out


def check_text():
    s, d, dd = read("starts"), loops(), read("dd")
    out = ["## Checks", ""]
    one = s.drop_duplicates(["game", "copy"])
    err = ((s.nc_here - s.nc_run).abs() / s.nc_run.clip(lower=1e-15))
    out += [f"- UCF's runs with the pinned binary: {int(one.same_as_f03.sum()):,} of {int(one.checkpoints.sum()):,} checkpoints shared with `results/f03-ucf-runs.csv.gz`'s runs have the same NashConv bit for bit "
            f"({len(one)} runs). The strategies read here have the run's NashConv at that point: largest difference {(s.nc_here - s.nc_run).abs().max():.1e} of the range, or {err[s.nc_run > 1e-12].max():.1e} relative above 1e-12.",
            f"- LP loops: {len(d):,} loops, {int(d.solves.sum()):,} solves up to the exact one. Every loop ended exact: {bool(d.exact.all())}. Solves whose basis could not be refined: {int(d.unrefined.sum())}. "
            f"Largest entry clipped: {d.clipped_max.max():.1e}. Largest difference between a loop's value and the full LP's: "
            f"{(d.value_end - d.game.map(d[d.start == 'full'].set_index('game').value_end)).abs().max():.1e} of the range. Largest final NashConv: {d.nc_end.max():.1e}."]
    q = read("sides")
    j = d.merge(q, on=["game", "start", "copy"])
    a, b = j["first"] & (j[["gap_p1", "gap_p2"]].max(axis=1) > EXACT), (j.nc_nearest <= EXACT) & (j[["near_gap_p1", "near_gap_p2"]].max(axis=1) > EXACT)
    out += [f"- Consistency: an exact solution on a set means both sets hold an equilibrium strategy. Exceptions among {int(j['first'].sum())} exact first solves: {int(a.sum())}; among "
            f"{int((j.nc_nearest <= EXACT).sum())} exact nearest points: {int(b.sum())}. Lowest gap (0 up to rounding): {j[['gap_p1', 'gap_p2', 'near_gap_p1', 'near_gap_p2']].min().min():.1e}."]
    if dd is not None:
        out += [f"- Double-double NashConv of {len(dd)} final strategies (UCF at 5,000, full LP, double oracle): largest {dd.nc_dd.max():.1e}, smallest {dd.nc_dd.min():.1e}; the plans meet their "
                f"constraints within {dd.constraint_error.max():.1e}."]
    return out + [""]


# ---------------------------------------------------------------- the ladder


def slope(x, y):
    """Log-log least squares slope with its 95% interval, and R^2"""
    from scipy.stats import t as student
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return "–"
    b, a = np.polyfit(x, y, 1)
    r = y - a - b * x
    se = np.sqrt(r @ r / (n - 2) / ((x - x.mean()) ** 2).sum())
    w = student.ppf(0.975, n - 2) * se
    return f"{b:.2f} ± {w:.2f} (R² {1 - r @ r / ((y - y.mean()) ** 2).sum():.3f}, n {n})"


def ladder_text():
    d = read("ladder")
    if d is None:
        return []
    near, on, sides = read("ladder-near"), read("ladder-on"), read("ladder-sides")
    out = ["## The ladder", ""]
    for fam, what, unit in (("leduc", "Leduc by ranks", "Ranks"), ("dice", "Liar's dice, one die each, by sides", "Sides")):
        x = d[d.family == fam]
        if not len(x):
            continue
        out += [f"### {what}", "", "Seconds are wall clock. `Set`: allowed sequences. `LP`: sequences in the program (dead infosets left out). Full LP: the faster of simplex and interior point.", ""]
        rows, size = [], []
        for n, y in x.groupby("n"):
            z = y.set_index("start")
            fs = [z.loc[k] for k in ("full-simplex", "full-ipm") if k in z.index and z.loc[k].exact]
            f = min(fs, key=lambda q: q.wall_s)
            rec = {"n": n, "seqs": f.sequences, "nnz": f.payoff_nnz, "lp_nnz": f.nnz_end, "full_s": f.wall_s, "support": f.support_end}

            def loop(tag):
                if tag not in z.index:
                    return "–"
                q = z.loc[tag]
                return (f"{int(q.rounds)} r, " if q.exact else f"cut after {int(q.solves)} solves, ") + f"{q.wall_s:.2f} s"
            for tag in ("ucf1000", "ucf5000", "pdcfr1000", "pdcfr5000", "oracle-best", "oracle"):
                if tag in z.index:
                    q = z.loc[tag]
                    rec.update({tag + "_first": q.seqs_first, tag + "_end": q.seqs_end if q.exact else np.nan, tag + "_nnz": q.nnz_end if q.exact else np.nan, tag + "_s": q.wall_s if q.exact else np.nan,
                                tag + "_set": q.set_first, tag + "_before": q.cfr_s})
            rec["pass_ms"] = z.loc["pdcfr5000"].pass_ms if "pdcfr5000" in z.index else np.nan
            size.append(rec)
            rows.append([n, int(f.sequences), int(f.payoff_nnz), f"{z.loc['full-simplex'].wall_s:.2f}" + ("" if z.loc["full-simplex"].exact else " (cut)"),
                         f"{z.loc['full-ipm'].wall_s:.2f}" + ("" if z.loc["full-ipm"].exact else " (cut)")]
                        + [loop(t) for t in ("ucf1000", "ucf5000", "pdcfr1000", "pdcfr5000", "cfr100-last", "random", "oracle-best", "oracle")])
        s = pd.DataFrame(size)
        out += table(rows, [unit, "Sequences", "Payoff entries", "Full, simplex s", "Full, interior s", "UCF 1,000", "UCF 5,000", "pdcfr+ 1,000", "pdcfr+ 5,000", "CFR 100 last", "Random", "Oracle, `best`", "Double oracle"])
        out += ["Sizes: share of the game's sequences.", ""]
        rows = []
        for r in s.to_dict("records"):
            g = lambda k: f"{r[k] / r['seqs']:.2f}" if k in r and r[k] == r[k] else "–"
            h = lambda k: f"{r[k] / r['lp_nnz']:.2f}" if k in r and r[k] == r[k] else "–"
            rows.append([r["n"], g("support"), g("ucf1000_set"), g("ucf1000_first"), g("ucf1000_end"), g("ucf5000_first"), g("ucf5000_end"), g("pdcfr5000_first"), g("pdcfr5000_end"), h("pdcfr5000_nnz"), g("oracle-best_end"), g("oracle_end")])
        out += table(rows, [unit, "Full LP's solution plays", "UCF 1,000: set", "first LP", "last LP", "UCF 5,000: first LP", "last LP", "pdcfr+ 5,000: first LP", "last LP", "its LP entries / full", "Oracle, `best`: last LP",
                            "Double oracle: last LP"])
        rows = []
        for lab, k in (("Sequences of the game", "seqs"), ("Payoff entries", "nnz"), ("Entries of the full LP", "lp_nnz"), ("Sequences the full LP's solution plays", "support"), ("Last LP from pdcfr+ at 5,000", "pdcfr5000_end"),
                       ("Entries of that LP", "pdcfr5000_nnz"), ("Last LP from UCF at 1,000", "ucf1000_end"), ("Last LP, oracle with `best`", "oracle-best_end"), ("Full LP, seconds", "full_s"),
                       ("Loop from pdcfr+ at 5,000, seconds", "pdcfr5000_s"), ("One pdcfr+ pass, sequence form, seconds", "pass_ms")):
            if k in s:
                rows.append([lab, slope(s.n, s[k]), slope(s[s.n >= (6 if fam == "leduc" else 4)].n, s[s.n >= (6 if fam == "leduc" else 4)][k])])
        out += [f"Exponents in the number of {unit.lower()} (least squares on logs, 95% interval):", ""] + table(rows, ["Quantity", "All rungs", "Larger rungs (6 up)" if fam == "leduc" else "Larger rungs (4 up)"])
        # the whole cost
        rows = []
        for n, y in x.groupby("n"):
            z = y.set_index("start")
            f = min((z.loc[k] for k in ("full-simplex", "full-ipm") if k in z.index and z.loc[k].exact), key=lambda q: q.wall_s)
            if "pdcfr5000" not in z.index:
                continue
            ms = z.loc["pdcfr5000"].pass_ms
            u = [z.loc[t] for t in ("ucf1000", "ucf5000") if t in z.index]
            o = on[(on.family == fam) & (on.n == n)] if on is not None else []
            nn = near[(near.family == fam) & (near.n == n)].set_index("start") if near is not None else pd.DataFrame()
            nr = lambda t: "–" if t not in nn.index else f"{'exact' if nn.loc[t].nc_nearest <= EXACT else e(nn.loc[t].nc_nearest)}, {nn.loc[t].nearest_s:.2f} s"
            best = [(q.passes * ms / 1e3 + nn.loc[t].nearest_s, t) for t, q in ((t, z.loc[t]) for t in ("ucf1000", "ucf5000") if t in z.index) if t in nn.index and nn.loc[t].nc_nearest <= EXACT]
            best = f"{min(best)[0]:.2f} ({min(best)[0] / f.wall_s:.1f}x)" if best else "–"
            rows.append([n, f"{f.wall_s:.2f}", best, " / ".join(f"{q.cfr_s:.1f}" for q in u) or "–", " / ".join(f"{q.passes * ms / 1e3:.1f}" for q in u) or "–", " / ".join(e(q.nc_start) for q in u) or "–",
                         nr("ucf1000"), nr("ucf5000"), f"{z.loc['pdcfr5000'].cfr_s:.1f}", e(z.loc["pdcfr5000"].nc_start), nr("pdcfr1000"), nr("pdcfr5000"),
                         "–" if not len(o) else (f"{int(o.iloc[0].work):,} in {o.iloc[0].seconds:.1f} s" if o.iloc[0].work > 0 else f"not by {int(o.iloc[0].end_work):,}, {o.iloc[0].end_seconds:.1f} s")])
        out += ["The whole cost. UCF's seconds (at 1,000 / 5,000) are the binary's, which walks the tree; beside them the same passes at the matrix engine's speed. `Nearest`: NashConv of the nearest point and its time. "
                "`UCF in matrix form, then nearest`: the first of UCF's two stops where the nearest point is exact, its passes at the speed of a plain `pdcfr+` pass (a guess at what UCF would cost there), over the full LP in brackets.", ""]
        out += table(rows, [unit, "Full LP, s", "UCF in matrix form, then nearest, s", "UCF, s", "UCF's passes, matrix form, s", "UCF's NashConv", "Nearest, UCF 1,000", "Nearest, UCF 5,000", "pdcfr+ to 5,000, s", "Its NashConv", "Nearest, pdcfr+ 1,000", "Nearest, pdcfr+ 5,000",
                            "UCF alone to 1e-13"])
    fi = read("ladder-first")
    if fi is not None:
        full = d[d.start.isin(["full-simplex", "full-ipm"]) & d.exact].groupby(["family", "n"]).wall_s.min()
        rows = []
        for (fam, n), x in fi.groupby(["family", "n"], sort=False):
            q = x.sort_values("passes").iloc[-1]
            hit = q.nc_nearest <= EXACT
            t = q.passes_s + q.tries_s
            f = full.get((fam, n), np.nan)
            rows.append([q.game, f"{int(q.passes):,}" if hit else f"not by {int(q.passes):,}", e(q.nc), e(q.nc_nearest), f"{q.passes_s:.1f}", f"{q.tries_s:.1f}", f"{f:.2f}", f"{t / f:.1f}x" if hit else f"over {t / f:.1f}x"])
        out += ["### Plain `pdcfr+` until the nearest point is exact (added after the first rungs)", "",
                "Everything on the sequence-form engine, so passes, tries and the LP are on one clock. Tries after 200, 250, 313, ... passes, up to 60,000 (30,000 at 30 ranks).", ""]
        out += table(rows, ["Game", "First exact at pass", "pdcfr+'s NashConv there", "Nearest point's", "Passes, s", "Tries, s", "Full LP, s", "Total over the full LP"])
    if sides is not None:
        out += ["### One-sided solves from UCF's sets", "",
                "Each player held to its own set with the opponent free: two LPs, whose value says whether the set holds an equilibrium strategy, and whose solutions are one when it does. Loss: value lost by each player, over the range. "
                "The seconds include both LPs. `With UCF's passes`: plus the passes at the speed of a plain `pdcfr+` pass in the sequence form.", ""]
        rows = []
        full = d[d.start.isin(["full-simplex", "full-ipm"]) & d.exact].groupby(["family", "n"]).wall_s.min()
        ms = d[d.start == "pdcfr5000"].set_index(["family", "n"]).pass_ms
        ps = d.set_index(["family", "n", "start"]).passes
        for r in sides.sort_values(["family", "n", "start"], ascending=[False, True, True]).itertuples():
            f, t = full[(r.family, r.n)], r.one_sided_s + ps[(r.family, r.n, r.start)] * ms[(r.family, r.n)] / 1e3
            ok = r.nc_one_sided <= EXACT
            rows.append([r.game, r.start, e(max(r.gap_p1, 0)), e(max(r.gap_p2, 0)), "yes" if ok else "no", f"{r.seqs_one_sided / r.sequences_full:.2f}", f"{r.one_sided_s:.2f}", f"{f:.2f}", f"{r.one_sided_s / f:.2f}", f"{t / f:.2f}"])
        out += table(rows, ["Game", "Start", "Loss, player 1", "Loss, player 2", "The pair is exact", "Sequences in the two LPs / game", "The two LPs, s", "Full LP, s", "LPs over full LP", "With UCF's passes"])
    return out


# ---------------------------------------------------------------- P4: the drift steps


def drift_choice():
    d = read("drift")
    d = d[d.kind == "tune"]
    base = d[d.arm == "none"].set_index("game").passes
    x = d[d.arm != "none"].copy()
    # a run that did not arrive counts as arriving where it was stopped (a bound that favours it)
    x["ratio"] = x.game.map(base) / x.cost.fillna(x.end + x.evals)
    g = x.groupby(["arm", "f", "factor", "K"]).agg(ratio=("ratio", gm), low=("ratio", "min"), high=("ratio", "max"), arrived=("passes", lambda v: v.notna().sum()), jumps=("jumps", "median")).reset_index()
    return g.sort_values(["arm", "ratio"], ascending=[True, False]), base


def tune_drift_text():
    g, base = drift_choice()
    out = ["## P4: constants of the steps", "",
           f"Chosen on {len(base)} other games. Ratio: plain `pdcfr+`'s passes to 1e-13 over the arm's cost (passes plus evaluations), geometric mean; a run cut before it arrived counts as arriving there. "
           "`f`: the window's share of the passes since the last jump. `Factor`: a jump must bring NashConv under this times the current one.", ""]
    out += table([[r.arm, f"{r.f:g}", f"{r.factor:g}", int(r.K), f"{r.ratio:.2f}", f"{r.low:.2f} to {r.high:.2f}", f"{r.arrived} of {len(base)}", f"{r.jumps:g}"] for r in g.itertuples()],
                 ["Step", "f", "Factor", "K", "Ratio", "Range", "Arrived", "Jumps, median"])
    pick = g.groupby("arm").head(1)
    out += ["Chosen: " + "; ".join(f"`{r.arm}` f {r.f:g}, factor {r.factor:g}, K {int(r.K)}" for r in pick.itertuples()) + ".", ""]
    return out


SEVEN = ["duel:seed=9", "duel:seed=68", "duel:seed=10", "duel:seed=64", "duel:seed=932+reveal:0.7", "duel:seed=55", "duel:seed=56"]
CYCLES = ["leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=34", "signal:seed=5"]


def plain():
    """Plain pdcfr+ (copy 1) from topic 18: per duel its readings, the first at or below 1e-13, and an estimate where there is none"""
    a = pd.read_csv(RESULTS / "t18-p1-nc.csv.gz")
    a = a[a["copy"].astype(float) == 1.0]
    b = pd.read_csv(RESULTS / "t18-extend-nc.csv.gz")
    x = pd.read_csv(RESULTS / "t18-extend.csv.gz").set_index("game")
    out = {}
    for g in SEVEN:
        c = pd.concat([a[a.game == g][["t", "nc"]], b[b.game == g][["t", "nc"]]]).sort_values("t")
        hit = c[c.nc <= 1e-13]
        if len(hit):
            out[g] = (c, float(hit.t.iloc[0]), None)
        else:                                                # decades per 100,000 passes over the last 500,000
            left = np.log10(np.exp(np.log(c[c.t > c.t.max() - 100_000].nc).mean()) / 1e-13)
            out[g] = (c, None, float(c.t.max() + left / x.slope_500k[g] * 1e5))
    return out


def level(t, nc, lo, hi):
    """Geometric mean of NashConv over passes lo to hi"""
    k = (np.asarray(t) >= lo) & (np.asarray(t) <= hi)
    return gm(np.maximum(np.asarray(nc)[k], 1e-18))


def drift_text():
    d = read("drift")
    if d is None or not (d.kind == "duels").any():
        return []
    m, base = meta(), plain()
    tr, ju = read("drift-trace"), read("drift-jumps")
    h = pd.read_csv(RESULTS / "t18-p1.csv.gz")
    h = h[h["copy"].astype(float) == 1.0].set_index("game").slow_h
    d["copy"] = d["copy"].astype(float)
    tr["copy"], ju["copy"] = tr["copy"].astype(float), ju["copy"].astype(float)
    out = ["## P4, P4a: the seven slow duels", "",
           "Cost to the first NashConv at or below 1e-13 of the range, in passes plus evaluations for jumps. Plain `pdcfr+`: topic 18's run, or a bound and (in brackets) an estimate from its last 500,000 passes. "
           "UCF: median `converged_work` of five copies. The ray runs were cut at half the plain run's arrival where that is measured, else at 500,000.", ""]
    rows, ratio = [], []
    for g in SEVEN:
        x = d[(d.kind == "duels") & (d.game == g)]
        c, hit, est = base[g]
        r = {"game": g, "plain": hit or 3e6, "est": hit or est, "ucf": m.work[g]}
        cell = []
        for arm in ("centre", "map", "bound", "search"):
            y = x[(x.arm == arm)].sort_values("copy")
            one = y[y["copy"] == 1.0].iloc[0]
            r[arm] = one.cost
            r[arm + "_end"] = one.end
            if arm in ("bound", "search"):
                cell.append(f"{one.cost:,.0f}" if one.cost == one.cost else f"not by {int(one.end):,}")
            else:
                cell.append(" / ".join(f"{v:,.0f}" if v == v else f"not by {int(e_):,}" for v, e_ in zip(y.cost, y.end)) + (f" ({int(one.jumps)} jumps)" if arm == "centre" else ""))
        ratio.append(r)
        rows.append([f"`{g}`", f"{hit:,.0f}" if hit else f"over 3,000,000 ({est:,.0f})", f"{m.work[g]:,.0f}"] + cell + [f"{2 * np.pi / h[g]:,.0f}"])
    out += table(rows, ["Duel", "Plain pdcfr+", "UCF", "Centre (copies 1, 2)", "Nearest point", "Ray, `bound`", "Ray, `search`", "One turn, passes"])
    r = pd.DataFrame(ratio)
    line = lambda v: f"{v.median():.1f} ({v.min():.1f} to {v.max():.1f})"
    rows = [["Centre", line(r.plain / r.centre), line(r.est / r.centre), line(r.ucf / r.centre), int((r.plain / r.centre >= 5).sum()), int((r.centre < r.ucf).sum())],
            ["Nearest point", line(r.plain / r["map"]), line(r.est / r["map"]), line(r.ucf / r["map"]), int((r.plain / r["map"] >= 5).sum()), int((r["map"] < r.ucf).sum())]]
    out += ["Speed-up, median (range) over the seven, copy 1:", ""] + table(rows, ["Step", "Over plain (bound)", "Over plain (estimate)", "Over UCF", "Duels at 5x or more", "Duels before UCF"])
    # rays: against the untouched run at the same passes
    rows = []
    for g in SEVEN:
        c, hit, est = base[g]
        cells = []
        for arm in ("bound", "search"):
            one = d[(d.kind == "duels") & (d.game == g) & (d.arm == arm) & (d["copy"] == 1.0)].iloc[0]
            t = tr[(tr.kind == "duels") & (tr.game == g) & (tr.arm == arm) & (tr["copy"] == 1.0)]
            hi = one.end
            lo = hi - 100_000
            both = t[t.t % 10_000 == 0].merge(c, on="t", suffixes=("", "_plain"))      # the same passes, since NashConv oscillates
            a, b = level(both.t, both.nc, lo, hi), level(both.t, both.nc_plain, lo, hi)
            cells += [int(one.jumps), e(a), f"{a / b:.2g}"]
        rows.append([f"`{g}`", f"{int(hi):,}", e(b)] + cells)
    out += ["The ray against the untouched run: NashConv (geometric mean of the readings every 10,000 passes over the last 100,000) and its ratio to plain's at the same passes. 1 means nothing gained.", ""]
    out += table(rows, ["Duel", "At passes", "Plain", "`bound`: jumps", "NashConv", "Ratio", "`search`: jumps", "NashConv", "Ratio"])
    # what a jump does
    ju["gain"] = ju.nc_before / ju.nc_after
    ju["turns"] = ju.window / (2 * np.pi / ju.game.map(h))
    j = ju[(ju.kind == "duels") & (ju["copy"] == 1.0)]
    rows = []
    for arm in ("centre", "bound", "search"):
        x = j[j.arm == arm]
        big = x[x.gain >= 100]
        rows.append([arm, len(x), f"{x.gain.median():.2f}", len(big), f"{big.turns.median():.2f} ({big.turns.min():.2f} to {big.turns.max():.2f})" if len(big) else "–", f"{(x.S_after / x.S_before).median():.3f}"])
    out += ["Accepted jumps on the seven: NashConv before over after, those that gain 100x or more with their window in turns of the slowest rotation, and the regret sums after over before.", ""]
    out += table(rows, ["Step", "Jumps", "Gain, median", "Jumps of 100x or more", "Their window, turns", "Sums after / before"])
    # last window before arrival
    last = j[j.arm == "centre"].groupby("game").tail(1)
    out += ["The centre's last jump: " + "; ".join(f"`{q.game}` at pass {int(q['pass']):,}, window {int(q.window):,} passes ({q.turns:.2f} turns), {e(q.nc_before)} to {e(q.nc_after)}" for _, q in last.iterrows()) + ".", ""]
    # cycles
    x = d[d.kind == "cycles"]
    if len(x):
        rows, rr = [], []
        for g in CYCLES:
            y = x[x.game == g]
            for k in sorted(y["copy"].unique()):
                z = y[y["copy"] == k].set_index("arm")
                none = z.cost.get("none")
                cell = []
                for arm in ("bound", "search", "centre"):
                    q = z.loc[arm]
                    arr = q.cost if q.cost == q.cost else np.nan
                    rr.append({"game": g, "copy": k, "arm": arm, "ratio": none / arr if arr == arr else np.nan, "bound": none / q.end})
                    cell.append((f"{arr:,.0f} ({none / arr:.2f}x)" if arr == arr else f"not by {int(q.end):,} (under {none / q.end:.2f}x)") + f", {int(q.jumps)} jumps")
                rows.append([f"`{g}`", "1" if k == 1.0 else "2", f"{none:,.0f}" if none == none else f"not by {int(z.loc['none'].end):,}"] + cell + [f"{m.work[g]:,.0f}"])
        out += ["### The four cycle games", "", "Cost to 1e-13, and the gain over the untouched run of the same copy.", ""]
        out += table(rows, ["Game", "Copy", "Plain pdcfr+", "Ray, `bound`", "Ray, `search`", "Centre", "UCF"])
        q = pd.DataFrame(rr)
        q["best"] = q.ratio.fillna(q.bound)
        out += ["Median gain over the eight runs (a run that did not arrive counts as arriving where it stopped): " + ", ".join(f"`{a_}` {v:.2f}" for a_, v in q.groupby("arm").best.median().items()) + ".", ""]
        j = ju[ju.kind == "cycles"]
        rows = [[arm, len(z), f"{z.gain.median():.2f}", f"{(z.S_after / z.S_before).median():.3f}", f"{(z.S_1000 / z.S_before).median():.2f}"] for arm, z in j.groupby("arm")]
        out += table(rows, ["Step", "Jumps", "Gain, median", "Sums after / before the jump", "Sums 1,000 passes later / before"])
    return out + where_text()


def where_text():
    w = read("drift-where")
    if w is None:
        return []
    w["hold"] = (w.gap_p1 <= EXACT) & (w.gap_p2 <= EXACT)
    w = w[w.nc > 1e-13].copy()
    w["ref"] = w[["nc", "nc_mid"]].min(axis=1)
    w["ray"] = (w.cosine > 0.9) & (w.straight > 0.9)
    out = ["### Where is there a ray?", "",
           "Plain `pdcfr+` on the 58 games at 2,000, 5,000 and 20,000 passes (readings under 1e-13 left out). `Cosine`: between the drift of the midpoints over two consecutive windows of a tenth of the run. "
           "`Straight`: share of the midpoints' movement in the second window that lies on a line. `Midpoint`: NashConv of the last midpoint over the last iterate's. The steps are NashConv over the *better* of iterate and midpoint, "
           "so that averaging two iterates is not credited to them: the best of ten steps along the ray, the full step to the bound, and the centre from the last half of the run; in brackets the share of readings at half or less. "
           "`Holds`: both players' supports (above 1e-9) hold an equilibrium strategy.", ""]
    rows = []
    for name, x in [("settled", w[w.settled]), ("not settled", w[~w.settled]), ("support holds", w[w.hold]), ("support does not hold", w[~w.hold]),
                    ("cosine and straight above 0.9", w[w.ray]), ("the same, not settled", w[w.ray & ~w.settled])] + [(f"at {t:,}", w[w.t == t]) for t in sorted(w.t.unique())]:
        q = lambda c: f"{(x[c] / x.ref).median():.2g} ({((x[c] / x.ref) <= 0.5).mean() * 100:.0f}%)"
        rows.append([name, len(x), x.game.nunique(), f"{x.cosine.median():.2f}", f"{(x.cosine > 0.9).mean() * 100:.0f}%", f"{x.straight.median():.2f}", f"{(x.nc_mid / x.nc).median():.2f}", q("nc_search"), q("nc_bound"), q("nc_centre")])
    out += table(rows, ["Readings", "n", "Games", "Cosine", "Above 0.9", "Straight", "Midpoint", "Best ray step", "Step to the bound", "Centre"])
    x = w[w.ray & ~w.settled].sort_values(["game", "t"])
    out += ["The readings with a straight drift on an unsettled support:", ""]
    return out + table([[f"`{q.game}`", f"{q.t:,}", e(q.nc), e(q.nc_mid), e(q.nc_search), e(q.nc_bound), e(q.nc_centre), f"{q.bound_passes:,.0f}", "yes" if q.hold else "no"] for q in x.itertuples()],
                       ["Game", "Passes", "NashConv", "Midpoint", "Best ray step", "Step to the bound", "Centre", "Passes to the bound", "Support holds"])


def main():
    out = ["# Topic 22: settle, then solve", "", "Built by `analysis/t22_tables.py` from `results/t22-*.csv.gz` and the stored runs of topics 03, 09 and 18. Exact: NashConv at most 1e-12 of the payoff range in the full game.", ""]
    for f in (check_text, tune_text, p1_text, p3_text, first_text, weak_text, ladder_text, tune_drift_text, drift_text):
        out += f()
    (RESULTS / "t22-tables.md").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"results/t22-tables.md: {len(out)} lines")


if __name__ == "__main__":
    if sys.argv[1:] == ["tune"]:
        print("\n".join(tune_text()))
    elif sys.argv[1:] == ["drift"]:
        print("\n".join(tune_drift_text()))
    elif sys.argv[1:]:
        print("\n".join({"p4": drift_text}.get(sys.argv[1], globals().get(sys.argv[1] + "_text"))()))
    else:
        main()
