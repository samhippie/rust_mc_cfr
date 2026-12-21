"""Topic 14 follow-up 3, second step: a two-cycle test in place of FREE (FLIP)

    python analysis/f14_flip.py

FLIP = UC + /pacefreeflip:0.2:20: the cap is lifted where the infoset's regret increment flipped
on more than 4 of its last 20 passes, in place of UCF's g < 0.001.

Data:
  sens8  FLIP on E18's sensitive seven and duel:seed=53 at 50,000, 5 scaled copies
         (results/f14-flipsens.csv), against UCF and UC on the same five scales (topic 09's
         results/f09-sens-run-*.csv; precise on both sides, so copies pair)
  61     FLIP on the 61 cheaper stalled games at 50,000, 2 scaled copies (f14-flip61.csv), against
         UCF's and UC's five shifted copies (rep-stalled61-ucf+uc+undo-1.csv.gz, plain)
  big    FLIP on liars-dice:sides=8 at 10,000 and leduc:ranks=13 at 20,000, one copy (the game
         itself; f14-flipbig.csv), against UCF's and UC's recorded run (the same game) and their
         scaled copies (rep2-bigsix.csv.gz; leduc:ranks=13 also f14-free13.csv)
Prediction: FLIP keeps liars-dice:sides=8 at the floor (unlike FREEH's -6.23) and is within 1.5x
of UCF on the 69 (here the 61) and the big six (here two of them). Against: it loses
liars-dice:sides=8 as FREEH did.

Writes results/f14-flip.md.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("f14_common", HERE / "f14_common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
pd = c.pd


def big_refs():
    spec2 = importlib.util.spec_from_file_location("rep2_tables", HERE / "rep2_tables.py")
    m = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(m)
    rec = m.recorded("bigsix", ["ucf", "uc"])
    new = m.rep2("bigsix")
    new = new[new.rule.isin(["ucf", "uc"])]
    d = pd.concat([rec, new], ignore_index=True)
    assert (d["shift"].astype(int) == 0).all()
    out = pd.DataFrame({"game": d.game, "rule": d.rule.map(c.REP_KEY), "copy": "scale:" + d["scale"].astype(str),
                        "nash_conv": d.nash_conv, "nash_conv_last": d.nash_conv_last})
    if c.source("f14-free13.csv").exists():
        out = pd.concat([out, c.finals(c.lab_runs(["free13"]), 20_000)], ignore_index=True)
    return out


def same_runs(d, a, b, games):
    """games where a and b give the same final NashConvs (1e-12 relative) in every paired copy"""
    same = []
    for g in games:
        x = d[(d.rule == a) & (d.game == g)].set_index("copy")
        y = d[(d.rule == b) & (d.game == g)].set_index("copy")
        common = x.index.intersection(y.index)
        if len(common) and all(np.isclose(x.loc[k, "nash_conv"], y.loc[k, "nash_conv"], rtol=1e-12, atol=0)
                               and np.isclose(x.loc[k, "nash_conv_last"], y.loc[k, "nash_conv_last"], rtol=1e-12, atol=0) for k in common):
            same.append(g)
    return same


def main():
    out = ["# Topic 14 follow-up 3: a two-cycle test in place of FREE", "",
           "Written by `analysis/f14_flip.py` (data in its docstring). Scores: log10 min(average, last iterate) NashConv at the budget, "
           "floored at 2e-15 x range (rel2). FLIP = UC + `/pacefreeflip:0.2:20`.", ""]
    if c.source("f14-flipsens.csv").exists():
        games = c.rep_shift.SENSITIVE + ["duel:seed=53"]
        d = c.scored(pd.concat([c.finals(c.lab_runs(["flipsens"]), 50_000), c.f09_sens(("UCF", "UC"))], ignore_index=True))
        out += ["## E18's sensitive seven and duel:seed=53 at 50,000 (5 copies each, same scales)", ""] + c.RATIO_HEAD
        for b in ("UCF", "UC"):
            out.append(c.ratio_row(f"FLIP / {b}", c.compare(d, "FLIP", b, games)))
        rf, ru = c.compare(d, "FLIP", "UCF", games), c.compare(d, "FLIP", "UC", games)
        same_uc, same_ucf = same_runs(d, "FLIP", "UC", games), same_runs(d, "FLIP", "UCF", games)
        out += ["", f"FLIP's runs equal UC's in every copy on {len(same_uc)} of {len(games)} games, UCF's on {len(same_ucf)}.", "",
                "| Game | FLIP: lowest / median / highest (copies) | UCF | UC | FLIP vs UCF | FLIP vs UC |", "|---|---|---|---|---|---|"]
        for g in games:
            o1 = "win" if g in rf["win"] else "loss" if g in rf["lose"] else "depends"
            o2 = "win" if g in ru["win"] else "loss" if g in ru["lose"] else "depends"
            out.append(f"| `{g}` | {c.spread(d, 'FLIP', g)} | {c.spread(d, 'UCF', g)} | {c.spread(d, 'UC', g)} | {o1} | {o2} |")
        out.append("")
    if c.source("f14-flip61.csv").exists():
        s61 = c.rep_shift.stalled_split()[0]
        d = c.scored(pd.concat([c.finals(c.lab_runs(["flip61"]), 50_000),
                                c.rep_rows("rep-stalled61-ucf+uc+undo-1.csv", rules={"ucf", "uc"}, steps=50_000)], ignore_index=True))
        out += ["## The 61 cheaper stalled games at 50,000 (FLIP 2 copies; UCF and UC 5)", ""] + c.RATIO_HEAD
        rs = {}
        for b in ("UCF", "UC"):
            rs[b] = c.compare(d, "FLIP", b, s61)
            out.append(c.ratio_row(f"FLIP / {b}, the 61", rs[b]))
        out.append(c.ratio_row("UCF / UC, the 61 (reference)", c.compare(d, "UCF", "UC", s61)))
        show = sorted(set(rs["UCF"]["win"]) | set(rs["UCF"]["lose"]) | set(rs["UCF"]["ten_median"]) | set(rs["UCF"]["ten_b_median"])
                      | set(rs["UC"]["win"]) | set(rs["UC"]["lose"]))
        out += ["", "| Game | FLIP | UCF | UC | FLIP vs UCF | FLIP vs UC |", "|---|---|---|---|---|---|"]
        for g in show:
            o1 = "win" if g in rs["UCF"]["win"] else "loss" if g in rs["UCF"]["lose"] else "depends"
            o2 = "win" if g in rs["UC"]["win"] else "loss" if g in rs["UC"]["lose"] else "depends"
            out.append(f"| `{g}` | {c.spread(d, 'FLIP', g)} | {c.spread(d, 'UCF', g)} | {c.spread(d, 'UC', g)} | {o1} | {o2} |")
        out.append("")
    if c.source("f14-flipbig.csv").exists():
        budgets = {"liars-dice:sides=8": 10_000, "leduc:ranks=13": 20_000}
        names = ["flipbig"] + sorted({f.name.removesuffix(".gz").removesuffix(".csv").removeprefix("f14-") for f in c.RESULTS.glob("f14-flipld8-*.csv*")})
        d = c.scored(pd.concat([c.finals(c.lab_runs(names), budgets.get), big_refs()], ignore_index=True))
        d = d[d.game.isin(budgets)]
        out += ["## Two of the big six", "", "FLIP: the game itself on both; on `liars-dice:sides=8` also scales 1 +- 1e-10 when "
                "results/f14-flipld8-*.csv exist. UCF and UC: the recorded run (the game itself) and rep2's scales 1 +- 1e-10 "
                "(results/rep2-bigsix.csv.gz; leduc:ranks=13 also 1 +- 2e-10, f14-free13.csv). rel2 per copy; the average alone in brackets.", "",
                "| Game | Budget | Copy | FLIP | UCF | UC |", "|---|---|---|---|---|---|"]
        for g, b in budgets.items():
            x = d[d.game == g]
            for k in sorted(set(x["copy"]), key=lambda k: (k != "scale:1", k)):
                cell = lambda r: " / ".join(f"{v.rel2:.2f} ({v.avg_rel2:.2f})" for v in x[(x.rule == r) & (x["copy"] == k)].itertuples()) or "-"  # noqa: E731
                out.append(f"| `{g}` | {b:,} | {k.removeprefix('scale:')} | {cell('FLIP')} | {cell('UCF')} | {cell('UC')} |")
            for r in ("FLIP", "UCF", "UC"):
                y = x[x.rule == r]
                fl = int((y.rel2 <= np.log10(2e-15 * y["range"]) + 1e-9).sum())
                out.append(f"| `{g}` | | at the floor | {fl} of {len(y)} ({r}) | | |" if r == "FLIP" else f"| | | | | {fl} of {len(y)} ({r}) | |" if r == "UCF" else f"| | | | | | {fl} of {len(y)} ({r}) |")
        out.append("")
    (c.RESULTS / "f14-flip.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
