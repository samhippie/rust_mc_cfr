"""Topic 10 follow-up 5: cycle attribution by intervention

    python analysis/f10_kick.py extract   from the windows of experiments/f10_kick.py
                                          -> results/f10-kick-identity.csv, f10-kick-swing.csv
    python analysis/f10_kick.py           the tables from those (.csv.gz) -> results/f10-kick.md

Identity: the two unkicked windows of a trajectory compared row by row (sigma, instant, regret;
every infoset's k, scale and pace), and each kicked window against the unkicked one over the passes
before the kick (they must agree there), at the kick's pass K (its rows are recorded after the
kick: only the kicked infoset's regrets may differ, by the factor 0.5, and its guess scale, which
gainp reads from k over the halved sum) and after it.

Swing: an infoset's mean L1 move of its strategy per pass, sum over actions of |sigma(t) -
sigma(t-1)|, over the 50 passes after the kick (the kick's pass K + 1 to K + 50); the effect of a
kick on an infoset is its swing kicked over its swing unkicked. Infosets that move (unkicked swing
above 1e-9) give the background: the median of that ratio over them and the share changed 2x or
more either way.
Prediction (follow-up 5): halving 2098's S changes the followers' (307, 99) swing by 2x or more
within 50 passes, and halving 307's changes 2098's by under 20%. Against: symmetric or reversed
effects.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("f10_common", HERE / "f10_common.py")
c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c)

KICK = c.SCRATCH / "kick"
R9K = {"k2098": (2098, 0.5), "k307": (307, 0.5), "k2098x2": (2098, 2.0), "k307x2": (307, 2.0)}
BK = {"k254": (254, 0.5), "k16": (16, 0.5)}
TRAJ = {"r9m": ("leduc:ranks=9+mistake:10:0.5", 1000, R9K, [2098, 307, 99]),
        "r9m-m": ("leduc:ranks=9+mistake:10:0.5 x0.9999999999", 1000, R9K, [2098, 307, 99]),
        "bets": ("leduc:bets=2-2", 10000, BK, [254, 16]),
        "bets-s": ("leduc:bets=2-2 x1.0000000001", 10000, BK, [254, 16])}
COLS = ["sigma", "instant", "regret"]
ICOLS = ["k", "scale", "pace"]


def load(stem):
    a = pd.read_csv(KICK / f"{stem}.csv").set_index(["step", "infoset", "action"]).sort_index()
    i = pd.read_csv(KICK / f"{stem}.infosets.csv").set_index(["step", "infoset"]).sort_index()
    return a, i


def diff(x, y, cols):
    if len(x) == 0:
        return np.nan
    return float((x[cols] - y.loc[x.index, cols]).abs().to_numpy().max())


def swing(a, lo, hi):
    s = a.sigma.unstack("action")
    d = s.groupby(level="infoset").diff().abs().sum(axis=1, min_count=1)
    d = d[(d.index.get_level_values("step") >= lo) & (d.index.get_level_values("step") <= hi)]
    return d.groupby(level="infoset").mean()


def extract():
    ident, rows = [], []
    for tag, (name, K, kicks, named) in TRAJ.items():
        a0, i0 = load(f"{tag}-none")
        if (KICK / f"{tag}-none2.csv").exists():
            a2, i2 = load(f"{tag}-none2")
            ident.append(dict(trajectory=name, check="unkicked, run twice", rows=len(a0), passes="all",
                              max_diff=max(diff(a2, a0, COLS), diff(i2, i0, ICOLS))))
        base = swing(a0, K + 1, K + 50)
        for kname, (I, F) in kicks.items():
            a1, i1 = load(f"{tag}-{kname}")
            st, ist = a1.index.get_level_values("step"), i1.index.get_level_values("step")
            pre, ipre = st < K, ist < K
            ident.append(dict(trajectory=name, check=f"kick at {I} by {F:g} against unkicked", rows=int(pre.sum()), passes=f"before {K}",
                              max_diff=max(diff(a1[pre], a0, COLS), diff(i1[ipre], i0, ICOLS))))
            # at K: the recorded regrets are taken after the kick, so only I's differ, by the factor
            at = a1[st == K]
            other = at[at.index.get_level_values("infoset") != I]
            mine = at[at.index.get_level_values("infoset") == I]
            ratio = (mine.regret / a0.loc[mine.index, "regret"]).replace([np.inf, -np.inf], np.nan).dropna()
            ident.append(dict(trajectory=name, check=f"kick at {I} by {F:g}: every other infoset at {K}", rows=len(other), passes=f"{K}",
                              max_diff=max(diff(other, a0, COLS), diff(i1[(ist == K) & (i1.index.get_level_values("infoset") != I)], i0, ICOLS),
                                           diff(mine, a0, ["sigma", "instant"]))))
            ident.append(dict(trajectory=name, check=f"kick at {I} by {F:g}: its regrets at {K} over unkicked, largest distance from {F:g}",
                              rows=len(ratio), passes=f"{K}", max_diff=float((ratio - F).abs().max())))
            post, ipost = st > K, ist > K
            ident.append(dict(trajectory=name, check=f"kick at {I} by {F:g} against unkicked", rows=int(post.sum()), passes=f"after {K}",
                              max_diff=max(diff(a1[post], a0, COLS), diff(i1[ipost], i0, ICOLS))))
            # the kick itself: I's regret sum halves at K, its strategy at K + 1 as unkicked would play
            k = swing(a1, K + 1, K + 50)
            for J in base.index:
                rows.append(dict(trajectory=name, kicked=I, factor=F, infoset=int(J), named=int(J) in named, swing_unkicked=float(base[J]),
                                 swing_kicked=float(k.get(J, np.nan))))
    pd.DataFrame(ident).to_csv(c.RESULTS / "f10-kick-identity.csv", index=False)
    pd.DataFrame(rows).to_csv(c.RESULTS / "f10-kick-swing.csv", index=False)
    c.gz("f10-kick-identity.csv")
    c.gz("f10-kick-swing.csv")


def tables():
    ident = pd.read_csv(c.source("f10-kick-identity.csv"))
    s = pd.read_csv(c.source("f10-kick-swing.csv"))
    s["ratio"] = s.swing_kicked / s.swing_unkicked
    out = ["# Topic 10 follow-up 5: cycle attribution by intervention", "",
           "Written by `analysis/f10_kick.py` (definitions in its docstring) from `results/f10-kick-identity.csv.gz` and `f10-kick-swing.csv.gz`.", "",
           "## Bit identity", "", "| trajectory | check | passes | rows | largest difference |", "|---|---|---|---|---|"]
    for _, r in ident.iterrows():
        out.append(f"| {r.trajectory} | {r.check} | {r.passes} | {r.rows} | {r.max_diff:g} |")
    out += ["", "## Swing over the 50 passes after the kick, kicked over unkicked", "",
            "| trajectory | kicked, by | " + "named infosets: swing unkicked -> ratio | " + "moving infosets | median ratio | changed 2x or more |",
            "|---|---|---|---|---|---|"]
    for (tr, I, F), x in s.groupby(["trajectory", "kicked", "factor"], sort=False):
        nm = x[x.named].sort_values("infoset", key=lambda v: v.map({2098: 0, 307: 1, 99: 2, 254: 0, 16: 1}))
        cells = ", ".join(f"{r.infoset}: {r.swing_unkicked:.2g} -> {r.ratio:.2f}" for _, r in nm.iterrows())
        mv = x[x.swing_unkicked > 1e-9]
        out.append(f"| {tr} | {I}, {F:g} | {cells} | {len(mv)} | {mv.ratio.median():.2f} | {((mv.ratio >= 2) | (mv.ratio <= 0.5)).mean():.0%} |")
    out.append("")
    (c.RESULTS / "f10-kick.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract()
    else:
        tables()
