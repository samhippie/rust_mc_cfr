"""Topic 15's new follow-up: which ingredient of UCF amplifies rounding? (shared with topic 16)

    python analysis/f15_ladder.py        (writes results/f15-ladder.md and results/f15-ladder.csv)

The ladder, cumulative (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse):
  1 pdcfr+                                               results/f15-ladder-plain.csv
  2 pdcfr+ + T (R/sparse)                                results/f15-ladder-plain.csv
  3 pdcfr+/gainp:10:0.6 + T                              results/f15-ladder-gain.csv
  4 pdcfr+/gainp:10:0.6/pace:0.1 + T (pace, no undo)     topic 09's results/f09-sens-run-K.csv
  5 pdcfr+/gainp:10:0.6/pace:0.1:undo + T (UNDO)         topic 09's
  6 UNDO with /pacecap:100 (UC)                          topic 09's
  7 UC with /pacecap:100:0.001 (UCF)                     topic 09's
  extra: pdcfr+/gainp:10:0.6 without T                   results/f15-ladder-gain.csv
On the five spreading games at 50,000, five copies each: the game scaled by K = 1, 1 +- 1e-10, 1 +- 2e-10
(topic 09's scales), all `lab run --jobs 1`, precise scoring, checkpoints 4 a decade (results/f15-repro.csv
shows this round's binary reproduces topic 09's runs bit for bit).

Score: log10 min(average, last iterate) NashConv at 50,000 (the last checkpoint at most 5 past it), floored
at 2e-15 x range (rel2) and 1e-15 (abs). Spread: highest minus lowest score over the five copies. Classes as
the rounding re-check counted them (#28 in the determinism report; analysis/rep_partb.py t15()): with the
reference points of topic 15's 30 parameter variants at 50,000 (lowest and highest, abs floor,
results/t15-runs.csv), a copy is 'floor' if its abs score is within 1 order of the lowest and that is -12 or
below, 'plateau' if within 1 order of the highest (and not floor), 'between' otherwise.
The spread "appears" at the first step whose rel2 spread exceeds 2 orders (the prediction's line); 1 order
is shown too.
Prediction: the spread appears with the pace (step 4 or 5), not with the gain's damping or the restarts.
Against: step 3 (+gainp) already spreads by more than 2 orders on at least 3 of the 5.
"""

import numpy as np
import pandas as pd

from f15_common import RESULTS, SPREADING, gzip_copy, ranges, read, score

T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
STEPS = [
    ("1", "PDCFR+", "pdcfr+", "f15-ladder-plain.csv"),
    ("2", "R/sparse", "pdcfr+" + T, "f15-ladder-plain.csv"),
    ("3", "+gainp", "pdcfr+/gainp:10:0.6" + T, "f15-ladder-gain.csv"),
    ("3x", "+gainp, no T", "pdcfr+/gainp:10:0.6", "f15-ladder-gain.csv"),
    ("4", "+pace", "pdcfr+/gainp:10:0.6/pace:0.1" + T, "f09"),
    ("5", "UNDO", "pdcfr+/gainp:10:0.6/pace:0.1:undo" + T, "f09"),
    ("6", "UC", "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100" + T, "f09"),
    ("7", "UCF", "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T, "f09"),
]
SCALES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
SHORT = {"leduc:bets=2-2": "leduc 2-2", "duel:seed=27": "duel 27", "duel:seed=24": "duel 24",
         "signal:seed=554+mistake:30:1:257": "signal 554", "signal:seed=9": "signal 9"}


def split_scale(gs):
    base, _, k = gs.partition("+scale:")
    return base, (k or "1")


def finals():
    frames = []
    for name in ("f15-ladder-plain.csv", "f15-ladder-gain.csv"):
        frames.append(read(name))
    for k in SCALES:
        frames.append(read(f"f09-sens-run-{k}.csv"))
    d = pd.concat(frames, ignore_index=True)
    parts = d.game.map(split_scale)
    d["base"] = [p[0] for p in parts]
    d["scale"] = [p[1] for p in parts]
    d = d[d.base.isin(SPREADING) & (d.steps <= 50_005)]
    rules = {r: (s, n) for s, n, r, _ in STEPS}
    d = d[d.rule.isin(rules)]
    last = d.loc[d.groupby(["base", "scale", "rule"]).steps.idxmax()].copy()
    last["step"] = last.rule.map(lambda r: rules[r][0])
    last["name"] = last.rule.map(lambda r: rules[r][1])
    rng = ranges(SPREADING)
    last["rel2"] = score(last.nash_conv, last.nash_conv_last, last.base.map(rng), "rel2")
    last["abs"] = score(last.nash_conv, last.nash_conv_last, 1.0, "abs")
    last["avg_rel2"] = score(last.nash_conv, last.nash_conv, last.base.map(rng), "rel2")
    return last


def classes(last):
    t = read("t15-runs.csv")
    ref = t[t.game.isin(SPREADING)].groupby("game").s50.agg(["min", "max"])
    lo, hi = last.base.map(ref["min"]), last.base.map(ref["max"])
    fl = (last["abs"] <= lo + 1) & (lo <= -12)
    pl = (last["abs"] >= hi - 1) & ~fl
    return np.where(fl, "floor", np.where(pl, "plateau", "between")), ref


def main():
    last = finals()
    last["cls"], ref = classes(last)
    n = last.groupby(["base", "step"]).size()
    assert (n == 5).all(), n[n != 5]
    out = ["# Which ingredient amplifies rounding? The ladder on the five spreading games", "",
           "Written by `analysis/f15_ladder.py`. " + " ".join(" ".join(__doc__.split("\n\n")[1:]).split()), ""]
    order = [s for s, *_ in STEPS]
    g = last.groupby(["base", "step"])
    summ = pd.DataFrame({
        "lowest": g.rel2.min(), "median": g.rel2.median(), "highest": g.rel2.max(),
        "spread_rel2": g.rel2.agg(lambda x: x.max() - x.min()), "spread_abs": g["abs"].agg(lambda x: x.max() - x.min()),
        "spread_avg": g.avg_rel2.agg(lambda x: x.max() - x.min()),
        "floor": g.cls.agg(lambda x: int((x == "floor").sum())), "plateau": g.cls.agg(lambda x: int((x == "plateau").sum())),
        "between": g.cls.agg(lambda x: int((x == "between").sum())),
    }).reset_index()
    summ["name"] = summ.step.map({s: nm for s, nm, *_ in STEPS})
    summ["o"] = summ.step.map({s: i for i, s in enumerate(order)})
    summ = summ.sort_values(["base", "o"])
    out += ["## Spread over the five copies, per step and game", "",
            "Spread in orders, rel2 (abs in brackets). Reference points for the classes below, from topic 15's variants (lowest and "
            "highest at 50,000, abs): " + ", ".join(f"`{g}` {r['min']:.1f} and {r['max']:.1f}" for g, r in ref.iterrows()) + ".", ""]
    cell = lambda r: f"**{r.spread_rel2:.2f}** ({r.spread_abs:.2f})"  # noqa: E731
    head = "| Step | Rule | " + " | ".join(SHORT[g] for g in SPREADING) + " |"
    sep = "|" + "---|" * (2 + len(SPREADING))

    def grid(fn):
        rows_ = [head, sep]
        for s_, nm, _, _ in STEPS:
            cells = [fn(summ[(summ.base == gm) & (summ.step == s_)].iloc[0]) for gm in SPREADING]
            rows_.append(f"| {s_} | {nm} | " + " | ".join(cells) + " |")
        return rows_

    out += grid(cell)
    out += ["", "**Floor / plateau / between** (#28's classes, abs scores):", ""]
    out += grid(lambda r: f"{r['floor']}/{r['plateau']}/{r['between']}")
    out += ["", "**Lowest / median / highest** (rel2):", ""]
    out += grid(lambda r: f"{r['lowest']:.2f} / {r['median']:.2f} / {r['highest']:.2f}")
    out += ["", "Rule strings: " + "; ".join(f"step {s} `{rule}`" for s, _, rule, _ in STEPS) + ".", ""]
    # where the spread appears
    rows = []
    main_steps = [s for s in order if s != "3x"]
    for gm in SPREADING:
        x = summ[summ.base == gm].set_index("step")
        first2 = next((s for s in main_steps if x.loc[s, "spread_rel2"] > 2), None)
        first1 = next((s for s in main_steps if x.loc[s, "spread_rel2"] > 1), None)
        rows.append((gm, first1, first2))
    out += ["## The step where the spread first appears (main ladder, steps 1-7)", "", "| Game | First step above 1 order | First step above 2 orders |",
            "|---|---|---|"]
    for gm, f1, f2 in rows:
        out.append(f"| `{gm}` | {f1 or 'none'} | {f2 or 'none'} |")
    s3 = summ[summ.step == "3"]
    n3 = int((s3.spread_rel2 > 2).sum())
    pace_first = sum(1 for _, _, f2 in rows if f2 in ("4", "5"))
    early = [gm for gm, _, f2 in rows if f2 in ("1", "2", "3")]
    out += ["", f"- Step 3 (+gainp) spreads by more than 2 orders on {n3} of 5 games (the against needs 3).",
            f"- The spread first passes 2 orders at step 4 or 5 on {pace_first} of 5; before the pace (steps 1-3) on "
            f"{len(early)}" + (f" ({', '.join('`' + g + '`' for g in early)})" if early else "") + "; never on "
            f"{sum(1 for *_, f2 in rows if f2 is None)}.", ""]
    # the extra step, and topic 03's note
    x3 = summ[summ.step == "3x"].set_index("base")
    out += ["## Extra: the gain's damping without restarts (`pdcfr+/gainp:10:0.6`)", "",
            "| Game | Spread rel2 | Lowest / median / highest |", "|---|---|---|"]
    for gm in SPREADING:
        r = x3.loc[gm]
        out.append(f"| `{gm}` | {r.spread_rel2:.2f} | {r.lowest:.2f} / {r['median']:.2f} / {r.highest:.2f} |")
    sig9 = last[(last.base == "signal:seed=9") & (last.step == "1")].sort_values("scale")
    out += ["", "## Topic 03's note: plain PDCFR+ on `signal:seed=9`", "",
            "Step 1's five copies at 50,000 (rel2): " + ", ".join(f"K = {r.scale}: {r.rel2:.2f}" for r in sig9.itertuples()) +
            ". Topic 03 saw the K = 1.0000000001 copy converge by 316,228 and K = 1 still at 3e-6 at 1,000,000; a 50,000 budget "
            "doesn't reach that horizon.", ""]
    verdict = ("confirmed" if pace_first >= 3 and n3 < 3 and not early else
               "refuted (the against holds)" if n3 >= 3 else "partly: neither as stated")
    out += ["## Verdict", "", f"- Against (step 3 spreads > 2 orders on at least 3 of 5): {n3} of 5.",
            f"- Prediction (the spread appears with the pace, step 4 or 5): on {pace_first} of 5 games; earlier on {len(early)}.",
            f"- Verdict: {verdict}.", ""]
    (RESULTS / "f15-ladder.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    keep = last[["base", "scale", "step", "name", "rule", "steps", "nash_conv", "nash_conv_last", "rel2", "abs", "cls"]].rename(columns={"base": "game"})
    keep.sort_values(["game", "step", "scale"]).to_csv(RESULTS / "f15-ladder.csv", index=False, float_format="%.6g")
    gzip_copy(RESULTS / "f15-ladder.csv")
    print("\n".join(out))


if __name__ == "__main__":
    main()
