"""Topic 15 follow-up 4: a sensitivity label from rounding copies, then P3 and P5 against it

    python analysis/f15_label.py         (writes results/f15-label.md and results/f15-label.csv)

Label: UCF's rounding copies of E11's 69 stalled games at 50,000 (no new runs).
  - the 61 cheaper games: five shifted copies each (results/rep-stalled61-ucf+uc+undo-1.csv.gz, rule ucf;
    audit_shift, plain scoring);
  - the 8 heavy games: the recorded run (results/e19-free-long, analysis/rep2_tables.py recorded()) and
    the game scaled by 1 +- 1e-10 (results/rep2-stalled8.csv.gz, rep2()): 3 copies on 5 games, only the
    recorded run on 3 (the re-check's budget ran out).
  Score: log10 min(average, last iterate) NashConv at 50,000, floored at 2e-15 x range (rel2) or 1e-15
  (abs). A game is sensitive if its copies span 3 orders or more (max - min of the scores).
P3 (as topic 15 ran it): topic 03's margin delta = min(delta_a, delta_b) at z (results/t03-runs.csv.gz,
  rule pdcfr+, the 58 LP-solvable stalled games); AUC of a positive having the smaller delta.
P5: results/rep-t15-cycle.csv.gz (the fixed-build `lab cycle` under UCF at 5,000, window 10; precise
  scoring of the cycle's NashConv), reduced as analysis/rep_partb.py t15_p5(): an infoset is near if
  its near_share >= 0.5; near = their count, near_share = near / infosets; AUC of a positive having the
  larger value.
Prediction (follow-up 4): near_share's AUC >= 0.75 against the new label, and log delta's < 0.65.
Against: near_share's AUC under 0.65.
"""

import sys
from itertools import combinations

import numpy as np
import pandas as pd

from f15_common import RESULTS, ROOT, auc, auc_band, gzip_copy, ranges, read, score

sys.path.insert(0, str(ROOT / "analysis"))
import rep2_tables  # noqa: E402  (puts experiments/ on the path too)
import rep_shift  # noqa: E402

LINE = 3.0


def copies():
    """one row per (game, copy): UCF at 50,000"""
    s = read("rep-stalled61-ucf+uc+undo-1.csv", dtype={"scale": str})
    s = s[(s.rule == "ucf") & (s.steps == 50_000)]
    a = pd.DataFrame({"game": s.game, "copy": "shift:" + s["shift"].astype(str), "nash_conv": s.nash_conv,
                      "nash_conv_last": s.nash_conv_last, "range": s["range"]})
    rec = rep2_tables.recorded("stalled", ["ucf"])
    new = rep2_tables.rep2("stalled8")
    new = new[new.rule == "ucf"]
    heavy = list(rep2_shift_budgets())
    b = pd.concat([pd.DataFrame({"game": rec.game, "copy": "recorded", "nash_conv": rec.nash_conv, "nash_conv_last": rec.nash_conv_last}),
                   pd.DataFrame({"game": new.game, "copy": "scale:" + new["scale"].astype(str), "nash_conv": new.nash_conv,
                                 "nash_conv_last": new.nash_conv_last})], ignore_index=True)
    b = b[b.game.isin(heavy)]
    b["range"] = b.game.map(ranges(heavy))
    d = pd.concat([a, b], ignore_index=True)
    d["rel2"] = score(d.nash_conv, d.nash_conv_last, d["range"], "rel2")
    d["abs"] = score(d.nash_conv, d.nash_conv_last, 1.0, "abs")
    return d


def rep2_shift_budgets():
    import rep2_shift
    return rep2_shift.budgets_of("stalled")


def labels(d):
    g = d.groupby("game")
    out = pd.DataFrame({"copies": g.size(), "span_rel2": g.rel2.agg(lambda x: x.max() - x.min()),
                        "span_abs": g["abs"].agg(lambda x: x.max() - x.min()), "low_rel2": g.rel2.min(), "high_rel2": g.rel2.max()})
    return out


def cycle_measures():
    c = read("rep-t15-cycle.csv")
    c = c.assign(near=c.near_share >= 0.5, live=c.g > 0)
    q = c.groupby("game").agg(infosets=("infoset", "size"), live=("live", "sum"), near=("near", "sum")).reset_index()
    q["near_share"] = q.near / q.infosets
    return q.set_index("game")


def margins():
    t = read("t03-runs.csv")
    t = t[t.rule == "pdcfr+"].set_index("game")
    return t[["sequences", "delta", "delta_a", "delta_b"]]


def recall_with_fewer(d, k, floor="rel2"):
    """among the 61 with five copies: the share of 5-copy positives still positive on k of the copies, over
    all subsets of k copies"""
    five = d[d["copy"].str.startswith("shift:")]
    pos = [g for g, x in five.groupby("game") if x[floor].max() - x[floor].min() >= LINE]
    if not pos:
        return np.nan, 0
    kept = []
    for g in pos:
        v = five[five.game == g][floor].to_numpy()
        kept.append(np.mean([np.ptp(v[list(c)]) >= LINE for c in combinations(range(len(v)), k)]))
    return float(np.mean(kept)), len(pos)


def main():
    d = copies()
    lab = labels(d)
    cyc = cycle_measures()
    m = margins()
    j = lab.join(cyc, how="left").join(m, how="left")
    j["log_delta"] = np.log10(j.delta)
    j["seven"] = j.index.isin(rep_shift.SENSITIVE)
    out = ["# Topic 15 follow-up 4: a sensitivity label from rounding copies", "",
           "Written by `analysis/f15_label.py`. " + " ".join(" ".join(__doc__.split("\n\n")[2:]).split()), ""]
    n_by = j.copies.value_counts().sort_index()
    out += [f"Copies per game: " + ", ".join(f"{int(n)} copies on {int(c)} games" for n, c in n_by.items()) + ".", ""]
    # the label's positives
    out += ["## The label", "", "| Game | Copies | Span rel2 | Span abs | Lowest / highest rel2 | In E18's seven |", "|---|---|---|---|---|---|"]
    show = j[(j.span_rel2 >= 2) | (j.span_abs >= 2) | j.seven].sort_values("span_rel2", ascending=False)
    for g, r in show.iterrows():
        out.append(f"| `{g}` | {r.copies} | {r.span_rel2:.2f} | {r.span_abs:.2f} | {r.low_rel2:.2f} / {r.high_rel2:.2f} | {'yes' if r.seven else ''} |")
    out += ["", "(Games with a span of 2 orders or more under either floor, and E18's seven.)", ""]
    # how fewer copies weaken the label
    r3, npos = recall_with_fewer(d, 3)
    r2, _ = recall_with_fewer(d, 2)
    out += [f"Fewer copies find fewer positives: of the {npos} games among the 61 that span 3 orders on their five copies (rel2), "
            f"a random 3 of the 5 copies still span 3 orders on {r3:.0%} of them on average, and 2 copies on {r2:.0%}. So a heavy game "
            "with 3 copies is labelled sensitive with about that recall, and the 3 heavy games with one copy can't be labelled at all.", ""]
    rows = []
    variants = {
        "66 with 3 or more copies": j.copies >= 3,
        "61 with 5 copies": j.copies >= 5,
        "69 (one-copy games as negatives)": j.copies >= 1,
    }
    measures = (("near_share", "near_share", 1), ("near", "near", 1), ("log delta (smaller in positives)", "log_delta", -1))
    for floor in ("rel2", "abs"):
        for vname, keep in variants.items():
            x = j[keep]
            for meas, col, sign in measures:
                z = x[x[col].notna()]
                yy = z[f"span_{floor}"] >= LINE
                a = auc(sign * z.loc[yy, col], sign * z.loc[~yy, col])
                lo, hi = auc_band(sign * z.loc[yy, col], sign * z.loc[~yy, col])
                rows.append(dict(floor=floor, set=vname, measure=meas, games=len(z), positives=int(yy.sum()), auc=a, lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    same = all(((j[f"span_{f}"] >= line) == (j[f"span_{f}"] >= LINE)).all() for f in ("rel2", "abs") for line in (2.0, 4.0))
    gap = j.span_rel2.sort_values(ascending=False)
    out += [f"The label doesn't depend on the line between 2 and 4 orders: {'the same games' if same else 'different games'} at 2, 3 and 4 "
            f"(rel2 and abs). The spans fall into two groups: {int((gap >= LINE).sum())} games at {gap[gap >= LINE].min():.2f} or more, "
            f"the rest at {gap[gap < LINE].max():.2f} or less.", ""]
    heavy3 = j[j.copies == 3]
    one = j[j.copies == 1]
    out += ["The heavy games: with 3 copies, " + ", ".join(f"`{g}` {r.span_rel2:.2f}" for g, r in heavy3.iterrows()) +
            " (span rel2); with one copy (no label possible), " + ", ".join(f"`{g}`" for g in one.index) + ".", ""]
    out += ["## AUCs against the label (3 orders)", "",
            "near_share and near: AUC of a positive having the larger value; log delta: of a positive having the smaller margin (topic 15's "
            "P3 direction). The band is the 5-95% range over 20,000 bootstrap resamples (positives and negatives resampled apart).", "",
            "| Floor | Set | Measure | Games | Positives | AUC | 5-95% |", "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| {r.floor} | {r.set} | {r.measure} | {r.games} | {r.positives} | {r.auc:.3f} | {r.lo:.2f} to {r.hi:.2f} |")
    # extra: a label from the whole UCF family's copies (UCF, UC or UNDO spans 3 orders on its five copies; the 61 only)
    s61 = read("rep-stalled61-ucf+uc+undo-1.csv", dtype={"scale": str})
    s61 = s61[s61.steps == 50_000]
    s61["rel2"] = score(s61.nash_conv, s61.nash_conv_last, s61["range"], "rel2")
    fam = s61.groupby(["game", "rule"]).rel2.agg(lambda v: v.max() - v.min()).unstack()
    fam_pos = fam.max(axis=1) >= LINE
    x = j.loc[fam.index]
    out += ["", f"Extra, a wider label: the game spans 3 orders (rel2) on the five copies of any one of UCF, UC and UNDO (the 61): "
            f"{int(fam_pos.sum())} positives (" + ", ".join(f"`{g}`" for g in fam.index[fam_pos]) + ").", ""]
    for meas, col, sign in measures:
        z = x[x[col].notna()]
        yy = fam_pos.reindex(z.index)
        lo, hi = auc_band(sign * z.loc[yy, col], sign * z.loc[~yy, col])
        out.append(f"- {meas}: AUC {auc(sign * z.loc[yy, col], sign * z.loc[~yy, col]):.3f} ({lo:.2f} to {hi:.2f}), {int(yy.sum())} positives of {len(z)}")
    # against E18's seven, on the same games, for comparison
    out += ["", "For comparison, the same measures against E18's seven (topic 15's original label; fixed-build cycle records):", ""]
    for meas, col, sign in (("near_share", "near_share", 1), ("near", "near", 1), ("log delta", "log_delta", -1)):
        z = j[j[col].notna()]
        out.append(f"- {meas}: AUC {auc(sign * z.loc[z.seven, col], sign * z.loc[~z.seven, col]):.3f} ({int(z.seven.sum())} positives of {len(z)})")
    main_rows = t[(t.floor == "rel2") & (t.set == "66 with 3 or more copies")].set_index("measure")
    share, delta = main_rows.loc["near_share"], main_rows.loc["log delta (smaller in positives)"]
    verdict = ("confirmed" if share.auc >= 0.75 and delta.auc < 0.65 else
               "refuted (the against holds)" if share.auc < 0.65 else "inconclusive")
    out += ["", "## Verdict (rel2, 3-order line, the 66 games with 3 or more copies)", "",
            f"- near_share: AUC {share.auc:.3f} ({share.lo:.2f} to {share.hi:.2f}), {int(share.positives)} positives of {int(share.games)}.",
            f"- log delta: AUC {delta.auc:.3f} ({delta.lo:.2f} to {delta.hi:.2f}), {int(delta.positives)} positives of {int(delta.games)} LP games.",
            f"- Prediction (share >= 0.75 and log delta < 0.65): {verdict}.", ""]
    (RESULTS / "f15-label.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    j.reset_index().rename(columns={"index": "game"}).to_csv(RESULTS / "f15-label.csv", index=False, float_format="%.6g")
    gzip_copy(RESULTS / "f15-label.csv")
    print("\n".join(out))


if __name__ == "__main__":
    main()
