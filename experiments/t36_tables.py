"""Topic 36: outcomes of the removals against flatness and gaps

    python experiments/t36_tables.py down GAME...      -> results/t36-down.md (or t36-held.md with --held)

Outcome of a removal, from UCF's copies: *cured* if most are solved by 10,000 iterations, *stuck* if most are unsolved at 50,000, else *between*.
P1's two signs, against the unchanged game: the flatness (smallest over largest singular value) rises fivefold, or is undefined because no
direction is coupled to the opponent any more (five games; counted as risen, see `undefined` in the table); the
smallest gap was below 1e-6 and is now above it and five times larger, or no unused action is left. All on the largest support (`wide_`). Written
before the traits of the changed games existed.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from t17_runs import RESULTS

FLAT, TIE, TIMES = 1e-3, 1e-6, 5
KINDS = ["action", "history", "deal", "merge", "board", "rank", "raises", "round", "transform", "unused"]


def load(tag=""):
    d, t = pd.read_csv(RESULTS / f"t36-down{tag}.csv.gz"), pd.read_csv(RESULTS / f"t36-down{tag}-traits.csv.gz")
    u = d[d.rule == "UCF"]
    u = u.assign(early=u.to11 <= 10_000, open=u.end > -11, t11=u.to11.fillna(np.inf))
    g = u.groupby(["game", "n", "kind", "what"]).agg(runs=("end", "count"), early=("early", "sum"), open=("open", "sum"), end=("end", "median"), t11=("t11", "median"), seqs=("sequences", "first"), nodes=("nodes", "first")).reset_index()
    g["out"] = np.select([g.early > g.runs / 2, g.open > g.runs / 2], ["cured", "stuck"], "between")
    r = d[(d.rule == "R/sparse")].set_index(["game", "n"]).end.rename("rsparse")
    c = d[(d.rule == "cfr")].set_index(["game", "n"]).settles.rename("settled")
    return g.join(r, on=["game", "n"]).join(c, on=["game", "n"]).merge(t.drop(columns=["kind", "what", "nodes"], errors="ignore"), on=["game", "n"], validate="one_to_one")


def signs(x, f):
    """P1's signs for one game's removals, with the flatness measure `f`"""
    b = x[x.n == 0].iloc[0]
    x = x[x.n > 0].copy()
    x["f"], x["gap"] = x[f"wide_{f}"], x.wide_gap
    x["raised"] = x.f.isna() | (x.f >= TIMES * b[f"wide_{f}"])
    x["freed"] = (b.wide_gap < TIE) & (x.gap.isna() | ((x.gap >= TIE) & (x.gap >= TIMES * b.wide_gap)))
    x["sign"] = x.raised | x.freed
    x["slow"] = (x.f < FLAT) | (x.gap < TIE)
    return b, x


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]


def share(s):
    return f"{int(s.sum())} of {len(s)}"


def main(games, tag=""):
    d = load(tag)
    out = [f"# Topic 36: one thing taken away{' (held-back games)' if tag else ''}", "", "Built by `experiments/t36_tables.py`. The script's docstring defines the terms.", ""]
    for game in games:
        x = d[d.game == game]
        b, y = signs(x, "F1")
        out += [f"## `{game}`", "", f"Unchanged: UCF {b.out}, level {b.end:.1f}; {b.seqs} sequences; F1 {b.wide_F1:.2g}, F2 {b.wide_F2:.2g}, F3 {b.wide_F3:.2g}, smallest gap {b.wide_gap:.2g}.", "", "**Outcomes by kind**", ""]
        out += md(["Removed", "n", "cured", "between", "stuck", "median F1", "median gap"], [[k, len(z), *[int((z.out == o).sum()) for o in ("cured", "between", "stuck")], f"{z.f.median():.2g}", f"{z.gap.median():.2g}"] for k in KINDS if len(z := y[y.kind == k])])
        out += ["**P1: how many show one of the two signs**", ""]
        rows = []
        for f in ("F1", "F2", "F3"):
            _, z = signs(x, f)
            for label, w in (("all", z), ("one action at one infoset", z[z.kind == "action"]), ("larger cuts", z[z.kind != "action"])):
                c, s = w[w.out == "cured"], w[w.out == "stuck"]
                rows.append([f, label, share(c.sign), share(c.raised), share(c.freed), share(s.sign), share(s.raised), share(s.freed)])
        out += [f"Flatness undefined: {', '.join(y[y.f.isna()].what + ' (' + y[y.f.isna()].out + ')') or 'none'}. Only one coupled direction, so F1 is 1: {', '.join(y[y.f == 1].what + ' (' + y[y.f == 1].out + ')') or 'none'}.", ""]
        out += md(["Flatness", "Removals", "cured: either", "flatness x5", "near-tie gone", "stuck: either", "flatness x5", "near-tie gone"], rows)
        out += ["**The pilot's lines on the changed games** (flatness under 1e-3 or gap under 1e-6)", ""]
        out += md(["", "stuck", "between", "cured"], [[label, *[int((z.out == o).sum()) for o in ("stuck", "between", "cured")]] for label, z in (("flat", y[y.f < FLAT]), ("near-tie", y[y.gap < TIE]), ("neither", y[~y.slow]))])
        z = y[~(y.gap < TIE)]
        t = z.t11.clip(upper=1e9)
        cor = lambda v: f"{spearmanr(v, t, nan_policy='omit').statistic:.2f}"  # noqa: E731
        out += [f"**P3**, {len(z)} removals without a near-tie, {int(np.isfinite(z.t11).sum())} of them solved: rank correlation with UCF's iterations: " + ", ".join(f"{n} {cor(v)}" for n, v in (("F1", z.wide_F1), ("F2", z.wide_F2), ("F3", z.wide_F3), ("gap", z.gap), ("sequences", z.seqs), ("nodes", z.nodes))) + ".", ""]
        e = y[y.kind == "deal"]
        out += [f"**P2**, a deal left out: solved by 50,000 in most copies {share(e.out != 'stuck')}, by 10,000 {share(e.out == 'cured')}.", ""]
    f = RESULTS / ("t36-held.md" if tag else "t36-down.md")
    f.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if not v.startswith("--")]
    if a[:1] != ["down"] or len(a) < 2:
        sys.exit(__doc__)
    main(a[1:], "-held" if "--held" in sys.argv else "")
