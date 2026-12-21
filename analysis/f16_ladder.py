"""Topic 16 follow-up 1: the ablation ladder from Restarted PCFR+ to UCF

    python analysis/f16_ladder.py        # writes results/f16-ladder.md

Steps (each adds one change to the one before):
  1 pcfr+/restart-avg:0.5                                          Restarted PCFR+ at 1/2 (the lab's kept-mass reading)
  2 pdcfr+/restart-avg:0.5                                         PDCFR+ as the base
  3 pdcfr+/guess:cur:1:0.5/restart-avg:0.5                         plus half prediction
  4 pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10       plus extrapolated restart candidates
  5 pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse            R/sparse: full prediction again, sparse
                                                                   checks, check growth 1.5 (three changes)
  6 pdcfr+/gainp:10:0.6/pace:0.1:undo + step 5's tail              UNDO: plus the gain's damping and the pace
  7 pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + tail     UCF: plus the pace cap and FREE

Runs and copies:
  half B at 5,000   steps 1-4: results/f16-halfb.csv (2 copies: the game scaled by 1 and 1 + 1e-10;
                    pinned binary lab-6c633a7+f16.exe, `lab run --jobs 1`, precise scoring).
                    Steps 5-7: the re-check's results/rep-mixed.csv (5 shifted copies, audit_shift,
                    plain scoring: the re-check predates the precise default).
  the 69 at 50,000  steps 1-4: results/f16-long69.csv (step 1: 2 copies, 5 on signal:seed=9 and
                    signal:seed=554+mistake:30:1:257; steps 2-4: 1 copy, 2 on the two signal games;
                    precise). Step 5 (R/sparse): the 61's two `lab run` copies (K = 1 and 1 + 1e-10,
                    results/rep-stalled61-rs@run+pdcfr@run-1+1.0000000001.csv), E11's recorded single run
                    on the 8 heavy games (results/e11-long.csv), and on the two signal games topic 15's
                    5 copies (results/f15-ladder-plain.csv, precise) in place of the re-check's 2.
                    Steps 6-7: the 61's five shifted copies (results/rep-stalled61-ucf+uc+undo-1.csv) and
                    on the 8 heavy games the recorded run (E17's results/e17-long.csv for UNDO, E19's
                    results/e19-free-long.csv for UCF) plus the copies in results/rep2-stalled8.csv
                    (1 +- 1e-10 where the re-check's budget reached them). Plain scoring on every reused
                    run except topic 15's.

Scores: log10 min(answer, last iterate) NashConv at the budget, floored (rel2 = 2e-15 x range, the
decision floor; abs = 1e-15 alongside) before any averaging. A step's per-game score is the mean over
its copies; ratios are geometric means over games of NashConv ratios, so adjacent steps' ratios
multiply to the whole ladder's exactly ('mean over copies'). The 5-95% band is
analysis/rep2_tables.py's: 20,000 draws, one copy per game and rule.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_common as fc  # noqa: E402

T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
STEP_RULES = {
    1: "pcfr+/restart-avg:0.5",
    2: "pdcfr+/restart-avg:0.5",
    3: "pdcfr+/guess:cur:1:0.5/restart-avg:0.5",
    4: "pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10",
    5: "pdcfr+" + T,
    6: "pdcfr+/gainp:10:0.6/pace:0.1:undo" + T,
    7: "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T,
}
REP_KEY = {"rs": 5, "undo": 6, "ucf": 7}
NAME = {1: "1 Restarted PCFR+ (1/2)", 2: "2 on PDCFR+", 3: "3 + half prediction", 4: "4 + extrapolation", 5: "5 R/sparse", 6: "6 UNDO", 7: "7 UCF"}
SIGNALS = ["signal:seed=9", "signal:seed=554+mistake:30:1:257"]


def step_of_rule(r):
    for k, v in STEP_RULES.items():
        if v == r:
            return k
    return None


def new_runs(name, budget):
    if not fc.source(name).exists():
        return pd.DataFrame()
    d = fc.finals(fc.read(name), budget)
    d["step"] = d.rule.map(step_of_rule)
    d = d[d.step.notna()].copy()
    d["step"] = d.step.astype(int)
    d["source"] = name
    return d


def reused_half_b():
    d = fc.read("rep-mixed.csv", dtype={"scale": str})
    d = d[d.rule.isin(REP_KEY)]
    d = fc.rep_finals(d, {})
    d["step"] = d.rule.map(REP_KEY)
    d["source"] = "rep-mixed.csv"
    return d


def reused_69():
    st = fc.stalled()
    heavy = fc.heavy8()
    first = pd.concat([fc.read("rep-stalled61-rs@run+pdcfr@run-1+1.0000000001.csv", dtype={"scale": str}),
                       fc.read("rep-stalled61-ucf+uc+undo-1.csv", dtype={"scale": str})], ignore_index=True)
    first = first[(first.steps == 50_000) & first.rule.isin(REP_KEY)]
    first = first.assign(source="rep-stalled61")
    rec = fc.rep2.recorded("stalled", list(REP_KEY)).assign(source="recorded (e11/e17/e19-long)")
    s8 = fc.rep2.rep2("stalled8")
    s8 = s8[s8.rule.isin(REP_KEY)].drop(columns=["wall", "mode"], errors="ignore").assign(source="rep2-stalled8")
    d = pd.concat([first, rec[rec.game.isin(heavy)], s8], ignore_index=True)
    d = fc.rep_finals(d, {})
    d = d.drop_duplicates(["game", "rule", "copy"])
    # R/sparse on the two signal games: topic 15's five scaled copies (precise) replace the re-check's two
    f15 = fc.read("f15-ladder-plain.csv")
    f15 = fc.finals(f15[f15.rule == STEP_RULES[5]], 50_000)
    f15 = f15[f15.game.isin(SIGNALS)].assign(rule="rs", source="f15-ladder-plain.csv")
    d = pd.concat([d[~((d.rule == "rs") & d.game.isin(SIGNALS))], f15], ignore_index=True)
    d["step"] = d.rule.map(REP_KEY)
    return d[d.game.isin(st)]


def assemble(new, reused):
    cols = ["game", "step", "copy", "source", "nash_conv", "nash_conv_last", "range"] + list(fc.FLOORS)
    d = pd.concat([x[cols] for x in (new, reused) if len(x)], ignore_index=True)
    d["copy"] = d["copy"].astype(str)
    for c in ["nash_conv", "nash_conv_last", "range"] + list(fc.FLOORS):
        d[c] = d[c].astype(float)
    d["rule"] = d.step.map(lambda s: f"s{s}")
    return d


def ladder_rows(d, games, floor):
    """per step: games, copies, score mean, ratio to the step before and to step 7, with bands"""
    have = [s for s in range(1, 8) if (d.step == s).any()]
    common = sorted(set.intersection(*[set(d[(d.step == s)].game) & set(games) for s in have])) if have else []
    means = d[d.game.isin(common)].groupby(["step", "game"])[floor].mean().unstack()
    rows = [f"| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |",
            "|---|---|---|---|---|---|"]
    out = {}
    for s in have:
        cp = d[(d.step == s) & d.game.isin(common)].groupby("game")["copy"].nunique()
        prev = fc.compare(d, common, f"s{s}", f"s{s - 1}", floor) if s > 1 and (s - 1) in have else None
        last = fc.compare(d, common, f"s{s}", "s7", floor) if s != 7 and 7 in have else None
        out[s] = {"mean": means.loc[s].mean(), "prev": prev, "last": last}
        rows.append(f"| {NAME[s]} | `{STEP_RULES[s]}` | {cp.min()}-{cp.max()} ({cp.median():g}) | {means.loc[s].mean():.3f} | "
                    f"{fc.fmt_ratio(prev)} | {fc.fmt_ratio(last)} |")
    return rows, common, out, means


def split_rows(means, floor_label):
    """the whole gap (step 1 over step 7) and its parts, from per-game means (exact telescoping)"""
    if not all(s in means.index for s in (1, 2, 4, 5, 7)):
        return ["(steps missing)"], {}
    d = lambda a, b: float((means.loc[a] - means.loc[b]).mean())
    parts = {"whole gap: step 1 over step 7": d(1, 7), "base switch: step 1 over step 2": d(1, 2),
             "half prediction: 2 over 3": d(2, 3) if 3 in means.index else np.nan, "extrapolation: 3 over 4": d(3, 4) if 3 in means.index else np.nan,
             "to R/sparse: 4 over 5": d(4, 5), "published-style parts: 2 over 5": d(2, 5), "steps 1-4: 1 over 4": d(1, 4),
             "after R/sparse: 5 over 7": d(5, 7), "gain and pace with UNDO: 5 over 6": d(5, 6) if 6 in means.index else np.nan,
             "cap and FREE: 6 over 7": d(6, 7) if 6 in means.index else np.nan}
    rows = [f"| part ({floor_label}) | ratio | share of the gap's log |", "|---|---|---|"]
    for k, v in parts.items():
        rows.append(f"| {k} | {10 ** v:.3g} | {v / parts['whole gap: step 1 over step 7']:.0%} |")
    return rows, parts


def main():
    a, b = fc.halves()
    st = fc.stalled()
    heavy = fc.heavy8()
    out = ["# Topic 16 follow-up 1: the ablation ladder", "", "Written by `analysis/f16_ladder.py`. " +
           " ".join(__doc__.split("\n\n")[1:4]).replace("\n", " "), ""]
    verdict = {}
    for label, games, new, reused in (("Half B of the 192 at 5,000", b, new_runs("f16-halfb.csv", 5000), reused_half_b()),
                                      ("E11's 69 stalled games at 50,000", st, new_runs("f16-long69.csv", 50_000), reused_69())):
        d = assemble(new, reused)
        for floor in fc.FLOORS:
            rows, common, res, means = ladder_rows(d, games, floor)
            out += [f"## {label}, floor {floor} ({len(common)} games with every step)", ""] + rows + [""]
            srows, parts = split_rows(means, floor)
            out += srows + [""]
            verdict[(label, floor)] = (parts, res, len(common))
        if label.startswith("E11"):
            # the gap on the re-check's copies against the single recorded runs (topic 16's 54x)
            rec = fc.read("t16-long.csv")
            rec = fc.finals(rec[rec.rule == STEP_RULES[1]], 50_000)
            e19 = fc.read("e19-free-long.csv")
            e19 = fc.finals(e19[e19.rule == STEP_RULES[7]], 50_000)
            m = rec.set_index("game").join(e19.set_index("game"), lsuffix="_r", rsuffix="_u", how="inner")
            m = m[m.index.isin(st)]
            out += ["### The 54x gap, then and now", ""]
            for floor in fc.FLOORS:
                single = 10 ** (m[f"{floor}_r"] - m[f"{floor}_u"]).mean()
                c = fc.compare(d, st, "s1", "s7", floor)
                out.append(f"- floor {floor}: topic 16's single runs (t16-long, e19-free-long; {len(m)} games): {single:.3g}x; "
                           f"on the copies here: {fc.fmt_ratio(c)} ({c['n'] if c else 0} games; UCF better in every copy on "
                           f"{c['lose'] if c else '-'}, worse in every copy on {c['win'] if c else '-'})")
            out.append("")
            # per-game: the two signal games, every step's copies
            out += ["### The two signal games (every step, lowest / median / highest copy, rel2)", "",
                    "| game | " + " | ".join(NAME[s] for s in range(1, 8)) + " |", "|---|" + "---|" * 7]
            for g in SIGNALS:
                cells = []
                for s in range(1, 8):
                    x = d[(d.game == g) & (d.step == s)]["rel2"]
                    cells.append(f"{x.min():.2f} / {x.median():.2f} / {x.max():.2f} ({len(x)})" if len(x) else "-")
                out.append(f"| `{g}` | " + " | ".join(cells) + " |")
            out.append("")
            # heavy 8 against the 61
            for floor in ("rel2",):
                for name, gs in (("the 61", [g for g in st if g not in heavy]), ("the heavy 8", heavy)):
                    rows, common, res, means = ladder_rows(d, gs, floor)
                    out += [f"### {name}, floor {floor} ({len(common)} games)", ""] + rows + [""]
    out += ["## Verdict lines", ""]
    for (label, floor), (parts, res, n) in verdict.items():
        if not parts:
            continue
        g = parts["whole gap: step 1 over step 7"]
        out.append(f"- {label}, {floor}, {n} games: whole gap {10 ** g:.3g}x; base switch {10 ** parts['base switch: step 1 over step 2']:.3g}x; "
                   f"steps 1-4 close {10 ** parts['steps 1-4: 1 over 4']:.3g}x ({parts['steps 1-4: 1 over 4'] / g:.0%} of the log); "
                   f"after R/sparse {10 ** parts['after R/sparse: 5 over 7']:.3g}x ({parts['after R/sparse: 5 over 7'] / g:.0%})")
    out.append("")
    (fc.RESULTS / "f16-ladder.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
