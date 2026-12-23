"""Topic 32, first step: every number quoted in the topic file -> results/t32-tables.md"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import t32_theory as Th  # noqa: E402

RES, OUT = ROOT / "results", []
ORDER = ["full", "half", "R/sparse", "nopace", "noundo", "UCF", "fitskip"]


def say(*lines):
    OUT.extend(lines)


def table(d):
    d = d.reset_index()
    say("| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns))
    for r in d.itertuples(index=False):
        say("| " + " | ".join("-" if isinstance(v, float) and not np.isfinite(v) else f"{v:,.0f}" if isinstance(v, float) and abs(v) >= 100 else f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
    say("")


def main():
    say("# Topic 32, first step", "", "Written by `analysis/t32_tables.py`. Iterations to 1e-12 of the range, better of answer and last iterate.", "", "## The dial: medians over copies", "")
    d = pd.read_csv(RES / "t32-dial.csv")
    m = d.groupby(["family", "other", "d", "rule"]).best.median().unstack()[ORDER]
    table(m.sort_index(ascending=[True, True, False]))
    q = d.groupby(["family", "other", "d", "rule"]).best.agg(["min", "max"])
    say(f"Largest spread between copies (max / min), other share 0.4 or 0.6: " + ", ".join(f"{r} {(q['max'] / q['min']).unstack()[r][lambda s: s.index.get_level_values('other') != 0.5].max():.1f}" for r in ORDER), "")
    say("Exponents of the median (least squares in logs), d <= 0.03", "")
    fit = lambda s: np.polyfit(np.log(s.index), np.log(s.values), 1)[0]  # noqa: E731
    e = pd.DataFrame({r: {k: fit(m[r].loc[k][lambda s: s.index <= 0.03]) for k in m.index.droplevel("d").unique()} for r in ORDER}).round(2)
    e.index = [f"{a}* = d, {b}" if a != "cai" else "Cai et al." for a, b in e.index]
    table(e)
    w = d[(d.d == 0.001) & d.rule.isin(["full", "half"])].pivot_table(index=["family", "other", "copy"], columns="rule", values="best")
    say("P1a, full / half at d = 0.001, smallest and largest over copies: " + "; ".join(f"{k}: {v.min():.1f} to {v.max():.1f}" for k, v in (w.full / w.half).groupby(["family", "other"])), "")
    say("## The formula: passes x d^2", "")
    rows = []
    for fam in ("x", "y"):
        for o in (0.4, 0.6):
            for r, th in (("full", 1.0), ("half", 0.5)):
                C, ratio, S1, S2 = Th.formula(o, th, fam == "x")
                rows.append({"family": f"{fam}* = d", "other": o, "rule": r, "start S1 S2 / P": ratio, "formula": C, **{f"lab, d = {k:g}": m[r][fam, o, k] * k * k for k in (0.01, 0.003, 0.001, 0.0003)}})
    table(pd.DataFrame(rows).set_index("family"))
    h, w = pd.read_csv(RES / "t32-hold.csv"), pd.read_csv(RES / "t32-window.csv")
    say(f"Sums held (T2): {(h.best.notna() == (h.rho > 1)).sum()} of {len(h)} runs as predicted.", "")
    g = w.groupby(["family", "th", "other"]).best.count().reset_index(name="n")
    g["ratio"] = [Th.formula_start(o, th, f == "x") for f, th, o in zip(g.family, g.th, g.other)]
    far = (g.ratio - 1).abs() > 0.05
    bad = far & ((g.n >= 2) != (g.ratio >= 1))
    say(f"Window (T1): {len(g)} points, {far.sum()} off the 5% margin, {bad.sum()} of them wrong; by prediction scale: {bad.groupby(g.th).sum().to_dict()}.", "")

    d2 = pd.read_csv(RES / "t32-dial2.csv")
    m2 = d2.groupby(["family", "other", "d", "rule"]).best.median().unstack()[ORDER]
    say("Two more lines, the other share at 0.55 and 0.7: medians of five copies", "")
    table(m2.sort_index(ascending=[True, True, False]))
    e2 = pd.DataFrame({r: {k: fit(m2[r].loc[k][lambda s: s.index <= 0.03]) for k in m2.index.droplevel("d").unique()} for r in ORDER}).round(2)
    e2.index = [f"{a}* = d, {b}" for a, b in e2.index]
    table(e2)
    st, sr = pd.read_csv(RES / "t32-start.csv"), pd.read_csv(RES / "t32-start-random.csv")
    say("The window by the strategies of the first pass (T3): y* solved within 30,000 passes at d = 0.001, own PDCFR+", "")
    rows = []
    for (a, b, th, k, e0), g0 in st.groupby(["x0", "y0", "th", "k", "early"], sort=False):
        span = lambda c: " ".join(f"{v:.2f}" for v in g0.y[g0[c]]) or "none"  # noqa: E731
        rows.append({"start": f"({a}, {b})", "scale": th, "first passes": f"{k} at {e0}" if k else "same", "predicted": span("fast"), "measured": span("solved")})
    table(pd.DataFrame(rows).set_index("start"))
    for what, z0 in (("table cases", st), ("random starts", sr)):
        off = (z0.ratio - 1).abs() > 0.05
        say(f"{what}: {len(z0)} points, {off.sum()} off the 5% margin with {(off & (z0.fast != z0.solved)).sum()} wrong; on the margin {(~off).sum()} with {(~off & (z0.fast != z0.solved)).sum()} wrong, of which predicted slow and solved {(~off & ~z0.fast & z0.solved).sum()}.", "")

    say("## The square", "")
    s = pd.read_csv(RES / "t32-square.csv.gz")
    n = s.groupby(["x", "y", "rule"]).best.count().unstack()
    t = s.assign(t=s.best.fillna(50_000)).groupby(["x", "y", "rule"]).t.median().unstack()
    rows = []
    for a, b in (("full", "half"), ("UCF", "fitskip"), ("UCF", "noundo"), ("UCF", "nopace"), ("nopace", "R/sparse"), ("UCF", "full")):
        r = (t[a] / t[b])[lambda v: v.index.get_level_values("y") != 0.5]
        rows.append({"pair": f"{a} / {b}", "5%": r.quantile(.05), "median": r.median(), "95%": r.quantile(.95), "largest": r.max(), "smallest": r.min(), "10x slower": int((r >= 10).sum()), "10x faster": int((r <= 0.1).sum()),
                     "first >= 4 of 5, second <= 1": int(((n[a] >= 4) & (n[b] <= 1)).sum()), "the reverse": int(((n[b] >= 4) & (n[a] <= 1)).sum())})
    table(pd.DataFrame(rows).set_index("pair"))
    say("Points (of 441) where all five copies are solved: " + ", ".join(f"{r} {(n[r] == 5).sum()}" for r in ORDER), "")
    k = (n.fitskip >= 4) & (n.UCF <= 1)
    say(f"/fitskip solves >= 4 of 5 and UCF <= 1: {list(k[k].index)}. On unused copies 11 to 51, 2,000,000 iterations:", "")
    p = pd.read_csv(RES / "t32-points.csv")
    u = p.groupby(["x", "y", "rule"]).best.agg(["median", lambda v: (v <= 50_000).sum(), "count"]).unstack()
    u.columns = [f"{r} {dict(median='median', count='by 2M').get(c, 'by 50,000')}" for c, r in u.columns]
    table(u.loc[list(k[k].index) + [(0.01, 0.001), (0.005, 0.95), (0.999, 0.01)]])

    say("## Shrinking the duel", "", "Copies solved of 41 (201 to 241) by which dominated actions are kept (player 1's action 0 and player 2's action 1, for type 0 and type 1; 1 = kept)", "")
    c = pd.read_csv(RES / "t32-structure.csv", dtype={"kept": str})
    table(c[c.types == "whole"].drop(columns="types").set_index("kept"))
    f = c[c.types != "whole"]
    say(f"With one type fewer or merged: {len(f)} games, fewest copies solved: UCF {f.UCF.min()}, /fitskip {f.fitskip.min()}.", "")
    j = json.loads((RES / "t32-shrink.json").read_text())
    table(pd.DataFrame([{"order": o, "nodes": v["nodes"], "slots": v["slots"], "distinct payoffs": v["distinct"], **v["solved of 41"]} for o, v in j.items()]).set_index("order"))
    y = pd.read_csv(RES / "t32-small.csv")
    say("Order 3's game: copies solved", "")
    table(y.groupby(["check", "at"])[["runs", "UCF", "fitskip", "noundo", "nopace"]].sum().loc[["fresh", "long", "margin"]])
    z = y[y.check == "changed"]
    say(f"Every payoff changed by up to 5%: solved of {len(z)}: " + ", ".join(f"{r} {z[r].sum()}" for r in ("UCF", "fitskip", "noundo", "nopace")), "")
    times = lambda r: np.sort(np.r_[np.concatenate([np.array(v.split(), float) for v in y[y.check == 'long'][f'{r} times']]), [np.inf] * 41])[:41]  # noqa: E731
    say("Median time with 1,000,000 iterations: " + ", ".join(f"{r} {np.median(times(r)):,.0f}" for r in ("UCF", "fitskip", "noundo", "nopace")), "")
    b = pd.read_csv(RES / "t32-robust.csv")
    say("Solved of 40 changed games in 50,000 iterations", "")
    table(b.set_index(["game", "how", "e"])[["UCF", "fitskip", "noundo", "nopace"]].notna().groupby(level=[0, 1, 2]).sum())
    v = pd.read_csv(RES / "t32-support.csv")
    say("The changed duels by the number of actions the equilibrium plays", "")
    table(v.groupby("played").agg(games=("e", "size"), UCF_unsolved=("UCF", lambda s: s.isna().sum()), fitskip_unsolved=("fitskip", lambda s: s.isna().sum()), noundo_unsolved=("noundo", lambda s: s.isna().sum()), flatness=("flat", "median")))
    (RES / "t32-tables.md").write_text("\n".join(OUT), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
