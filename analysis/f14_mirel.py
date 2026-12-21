"""Topic 14 follow-up 6 (P6): MI-SPRM+'s growing floor per infoset, in the infoset's own units,
inside UCF (MIREL)

    python analysis/f14_mirel.py

MIREL = UCF + /mi:local:rel: each infoset's regrets, and the point it plays, are projected up to
a sum of count / ETA (ETA 1) times the L1 size of the regrets its last pass added; the count
starts at 1 and grows by 1 whenever the infoset's MI test fails (its instantaneous regrets moved
more than its strategy point), never falls.

Data (a screen, scaled down for budget):
  half A  at 5,000, 2 scaled copies (results/f14-mirelA.csv) against UCF's five shifted copies
          (rep-mixed.csv.gz)
  growth  leduc+noise:0.1:953+skew:2:122 and signal:seed=9 at 50,000, 5 scaled copies
          (f14-mirelgrow.csv) against UCF's five shifted copies (rep-stalled61-...)
  61      the 61 cheaper stalled games at 50,000, one copy (f14-mirel61.csv), against UCF's five
  ETA     an exploratory check, one copy at 5,000 on leduc and signal:seed=9 (results/f14-mirel-eta.csv):
          pcfr+ and UCF with /mi:local:rel at ETA 1, 100 and 10000, beside pcfr+/mi:local (absolute)
          and both rules without a floor; made by
            lab run --games leduc,signal:seed=9 --est full --jobs 2 --steps 5000 --points 1
              --out results/f14-mirel-eta.csv --algos pcfr+,pcfr+/mi:local,pcfr+/mi:local:rel,
              pcfr+/mi:100:local:rel,pcfr+/mi:10000:local:rel,UCF,UCF+/mi:local:rel,
              UCF+/mi:100:local:rel,UCF+/mi:10000:local:rel
          (UCF+/mi:... meaning /mi:... placed after UCF's pacecap, before /restart-avg)
P6 as follow-up 6 restates it: MIREL solves at least one of the two growth games (here: median
copy at -13 or better) and freezes at most 2 of the 69 (here the 61, one copy); against: it
freezes or slows as many as GROW (13 of the 69 10x behind UCF in topic 14's single runs).

Writes results/f14-mirel.md.
"""

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("f14_common", HERE / "f14_common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
pd = c.pd
GROWTH = ["leduc+noise:0.1:953+skew:2:122", "signal:seed=9"]


def halves():
    shuffled = sorted(c.rep_shift.mixed())
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def main():
    out = ["# Topic 14 follow-up 6: a relative MI floor inside UCF (screen)", "",
           "Written by `analysis/f14_mirel.py` (data in its docstring). Scores: log10 min(average, last iterate) NashConv at the budget, "
           "floored at 2e-15 x range (rel2).", ""]
    if c.source("f14-mirelA.csv").exists():
        A, _ = halves()
        d = c.scored(pd.concat([c.finals(c.lab_runs(["mirelA"]), 5000), c.rep_rows("rep-mixed.csv", rules={"ucf"})], ignore_index=True))
        r = c.compare(d, "MIREL", "UCF", A)
        out += ["## Half A at 5,000 (MIREL 2 copies, UCF 5)", ""] + c.RATIO_HEAD + [c.ratio_row("MIREL / UCF, half A", r), ""]
        out += [f"Won in every copy: {len(r['win'])}; lost in every copy: {len(r['lose'])}; 10x behind UCF in every copy: {len(r['ten_every'])}.", ""]
    ucf61 = c.rep_rows("rep-stalled61-ucf+uc+undo-1.csv", rules={"ucf"}, steps=50_000)
    if c.source("f14-mirelgrow.csv").exists():
        d = c.scored(pd.concat([c.finals(c.lab_runs(["mirelgrow"]), 50_000), ucf61], ignore_index=True))
        out += ["## The two growth games at 50,000 (5 copies each)", "", "| Game | MIREL: lowest / median / highest (copies) | copies at -13 or better | UCF |",
                "|---|---|---|---|"]
        for g in GROWTH:
            x = d[(d.rule == "MIREL") & (d.game == g)]
            out.append(f"| `{g}` | {c.spread(d, 'MIREL', g)} | {int((x.rel2 <= -13).sum())} of {len(x)} | {c.spread(d, 'UCF', g)} |")
        out.append("")
    if c.source("f14-mirel61.csv").exists():
        s61 = c.rep_shift.stalled_split()[0]
        d = c.scored(pd.concat([c.finals(c.lab_runs(["mirel61"]), 50_000), ucf61], ignore_index=True))
        r = c.compare(d, "MIREL", "UCF", s61)
        traj = c.lab_runs(["mirel61"])
        moved = {}
        for g in r["ten_every"]:
            x = traj[traj.base == g].set_index("steps")
            fl = 2e-15 * c.payoff_range(g)
            s = lambda st: np.log10(max(min(x.loc[st, "nash_conv"], x.loc[st, "nash_conv_last"]), fl))  # noqa: E731
            moved[g] = s(5623) - s(50_000)
        frozen = [g for g, m in moved.items() if m < 1]
        out += ["## The 61 cheaper stalled games at 50,000 (MIREL one copy, UCF 5)", ""] + c.RATIO_HEAD + [c.ratio_row("MIREL / UCF, the 61", r), ""]
        out += [f"10x behind UCF's worst copy: {len(r['ten_every'])} ({', '.join(f'`{g}`' for g in r['ten_every']) or 'none'}); "
                f"of them frozen (under an order of movement from 5,623 to 50,000): {len(frozen)} ({', '.join(f'`{g}`' for g in frozen) or 'none'}). "
                f"Ahead of UCF's best copy by an order: {len(r['ten_b_every'])} ({', '.join(f'`{g}`' for g in r['ten_b_every']) or 'none'}).", ""]
    if c.source("f14-mirel-eta.csv").exists():
        e = pd.read_csv(c.source("f14-mirel-eta.csv"))
        e = e[e.steps == 5000]
        out += ["## Exploratory: the floor's ETA (one copy, 5,000 iterations)", "",
                "NashConv in payoff units (average; last iterate in brackets).", "", "| Rule | leduc | signal:seed=9 |", "|---|---|---|"]
        for rule in dict.fromkeys(e.rule):
            cells = []
            for g in ("leduc", "signal:seed=9"):
                x = e[(e.rule == rule) & (e.game == g)]
                cells.append(f"{x.nash_conv.iloc[0]:.2g} ({x.nash_conv_last.iloc[0]:.2g})" if len(x) else "-")
            short = rule.replace("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001", "UCF").replace(c.T, "")
            out.append(f"| `{short}` | {cells[0]} | {cells[1]} |")
        out.append("")
    (c.RESULTS / "f14-mirel.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
