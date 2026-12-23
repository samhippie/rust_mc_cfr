"""Topic 36, P6: the local map against the outcomes of the removals

    python experiments/t36_map_tables.py      -> results/t36-map.md

Outcomes as in t36_tables (UCF's copies by majority: cured by 10,000, stuck at 50,000, else between). Written before any map of these games was seen.
What decides (amendment 6): UCF, the late window, `grows` = the pass with the window's median sums and mean weights has a factor above 1.
P6 holds if, among stuck versions, at least 70% grow with all actions AND don't without the switching ones, and at least 70% of the cured ones don't grow with all.
Against: less than 15 points between the shares of stuck and cured versions that grow with all actions. Else undecided.
Beside it: h > 2/3 as P6 was worded, the two other factors, R/sparse, the early window, and only versions whose F2 changed by more than 5%.
"""
import numpy as np
import pandas as pd

from t17_runs import RESULTS
from t36_tables import load, md

EDGE = 2 / 3
SIGNS = {"factor, the run's own weights": "grows", "h above 2/3": "edge", "product of the passes": "product_grows", "along the run": "own_grows"}


def share(v):
    v = v.dropna()
    return f"{int(v.sum())} of {len(v)} ({100 * v.mean():.0f}%)" if len(v) else "none"


def main():
    m = pd.read_csv(RESULTS / "t36-map.csv.gz")
    m["edge"] = np.where(m.h.isna(), np.nan, m.h > EDGE)
    o = load()
    base = o[o.n == 0].set_index("game").wide_F2
    o["moved"] = (o.wide_F2.fillna(9) / o.game.map(base) - 1).abs() > 0.05
    m = m.merge(o[["game", "n", "out", "moved", "kind", "what"]], on=["game", "n"], how="left", validate="many_to_one")
    m = m[m.n > 0]
    out = ["# Topic 36, P6: does the step grow near the solution?", "", "Built by `experiments/t36_map_tables.py`, whose docstring defines the terms.", ""]
    for game in [None, *m.game.unique()]:
        out += [f"## {'Both games' if game is None else '`' + game + '`'}", ""]
        for (rule, moment), x in (m if game is None else m[m.game == game]).groupby(["rule", "moment"], sort=False):
            for label, y in (("all versions", x), ("only versions whose F2 changed", x[x.moved])):
                rows = []
                for name, c in SIGNS.items():
                    a, b = (y[y.actions == s].set_index(["game", "n"]) for s in ("all", "no_switch"))
                    j = a[[c, "out"]].join(b[c].rename("without"))
                    both = ((j[c] == 1) & (j.without != 1)).where(j[c].notna())
                    st, cu = j.out == "stuck", j.out == "cured"
                    rows.append([name, share(j[c][st].astype(float)), share(both[st].astype(float)), share(1 - j[c][cu].astype(float)), f"{100 * (j[c][st].astype(float).mean() - j[c][cu].astype(float).mean()):.0f}"])
                out += [f"**{rule}, {moment} window, {label}**", "", *md(["Sign", "stuck: grows", "stuck: grows, but not without the switching", "cured: doesn't grow", "points between"], rows)]
    u = m[(m.rule == "UCF") & (m.actions == "all")]
    out += ["## Sizes with all actions, UCF", "", *md(["Game", "Window", "Outcome", "n", "median h", "median factor", "share of the largest mode at switching infosets"],
            [[f"`{g}`", w, k, len(x), f"{x.h.median():.2f}", f"{x.factor.median():.3f}", f"{x.on_switching.median():.2f}"] for (g, w, k), x in u.groupby(["game", "moment", "out"])])]
    (RESULTS / "t36-map.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
