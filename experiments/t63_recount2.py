"""Topic 63, last step: everything counted again from the raw runs, with pandas and log10, without t63_lib's or t63_verdict2's sums

    python experiments/t63_recount2.py          against results/t63-last-table.csv
    python experiments/t63_recount2.py plain    NashConv of one run of settled3 and one of unsettled3 rebuilt in plain Python from the game's rules
"""

import re
import struct
import subprocess
import sys

import numpy as np
import pandas as pd

import t63_lib as T


def raw():
    parts = [pd.read_csv(f, dtype={"nash_conv": float}) for folder in ("runs", "built-runs") for f in sorted((T.HOME / folder).glob("*.csv"))]
    d = pd.concat(parts, ignore_index=True)
    d["way"] = np.where(d.estimator.str.startswith("os:"), "one", "every")
    d["decade"] = np.round(np.log10(d.touches), 3)
    d = d[d.decade.isin([6.0, 7.0, 8.0])]
    d["game"] = d.game.str.replace(r"^file:.*/(\w+)\.tree$", r"\1", regex=True)
    d["change"] = d.rule.map(lambda r: "delay" if "/delay" in r else "alpha 1" if r.startswith("dcfr:1:") else "")
    return d.drop_duplicates(["game", "rule", "way", "seed", "decade", "nash_conv"])      # amendment 2's check read one run three times


def recount():
    d = raw()
    for (g, w, c), rules in d.groupby(["game", "way", "change"]).rule:
        assert rules.nunique() == 1, (g, w, c, rules.unique())
    x = d.assign(l=np.log10(d.nash_conv.clip(lower=2e-12))).groupby(["game", "change", "decade", "way"]).l.agg(["mean", "count"])
    assert (x["count"] == 4).all(), x[x["count"] != 4]
    m = x["mean"].unstack("way")
    worst = 0
    told = pd.read_csv(T.RESULTS / "t63-last-table.csv", keep_default_na=False)
    names = {"loss 0": "liars-dice:4", "loss 0, literal": "liars-dice:4+mistake:0:0.5:258", **{f"loss {k}": f"liars-dice:4+mistake:{k}:0.5:258" for k in (3, 10, 30, 100)}}
    for r in told.itertuples():
        mine = m.loc[(names.get(r.name, r.name), "delay" if r.change == "delay" else "alpha 1" if r.change else "", round(np.log10(r.nodes), 3))]
        for a, b in ((mine.one, r.one_path), (mine.every, r.every_move), (mine.one - mine.every, r.ratio)):
            if b > 2e-12:
                worst = max(worst, abs(10 ** a / b - 1))
    print(f"{len(told)} lines of the table counted again: largest difference {worst:.2e}")
    at = lambda g, c, w: m.loc[(g, c, 8.0), w]  # noqa: E731
    for w in ("one", "every"):
        print("A1", w, "falls", round(10 ** np.mean([at(g, "", w) - at(g, "delay", w) for g in ("duel:seed=39", "duel:seed=73", "duel:seed=976+reveal:0.1")]), 3))
    print("A2 ratios", {g: round(10 ** (at(g, "", "one") - at(g, "", "every")), 3) for g in ("settled3", "unsettled3", "settled1", "lopsided3")})
    fall = lambda g, w: at(g, "", w) - at(g, "alpha 1", w)  # noqa: E731
    for w in ("one", "every"):
        print("B1", w, round(10 ** (fall("liars-dice:4+mistake:100:0.5:258", w) - fall("liars-dice:4", w)), 3))


def plain():
    from t63_built import name_of
    from t63_plain import BUILT, nash_conv
    L = float((BUILT / "lead.txt").read_text())
    for name in ("settled3", "unsettled3"):
        out = BUILT / f"{name}-one-1.f64"
        subprocess.run([str(T.HOME / "bin" / "t63_dump.exe"), name_of(name), T.OS, "1", str(out)], check=True, capture_output=True, creationflags=0x40)
        data = out.read_bytes()
        s = struct.unpack(f"<{len(data) // 8}d", data)
        ids = {}

        def number(history):                       # infosets in the order of the first visit: at each history player 1's, then player 2's, then the 9 that follow
            if len(history) < 3:
                ids[0, history], ids[1, history] = len(ids), len(ids) + 1
                for a in range(3):
                    for b in range(3):
                        number(history + ((a, b),))

        number(())
        assert len(s) == 3 * len(ids)
        mine = nash_conv(name, L, lambda p, h: s[3 * ids[p, h]:3 * ids[p, h] + 3])
        d = raw()
        theirs = d[(d.game == name) & (d.way == "one") & (d.seed == 1) & (d.decade == 8)].nash_conv.item()
        print(f"{name}, one path, seed 1, 1e8 nodes: rebuilt {mine!r}, the program {theirs!r}, difference {mine / theirs - 1:.1e}")


if __name__ == "__main__":
    T.settle()
    with T.lock():
        plain() if sys.argv[1:] == ["plain"] else recount()
