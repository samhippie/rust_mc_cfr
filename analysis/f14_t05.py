"""Topic 14 follow-ups: topic 05's irrelevant split under this round's rules

    python analysis/f14_t05.py

Topic 05 (follow-up 5) found that a hint that says nothing (t = 0: right with probability 1/3 of
3 ranks) costs UCF about 3 orders on signal:seed=48 (floor in every copy, against 10^-11.8 and
10^-11.4), while pdcfr+ is unchanged; a guess there: UCF's pace and gain thresholds see the
split infosets' smaller regrets. Of this round's rules, MIREL's floor is in each infoset's own
units and FLIP's freedom reads only signs, so a rule that is not hurt by the split is the
interesting outcome. Runs: results/f14-t05-A.csv (5 scaled copies at 5,000).

Writes results/f14-t05.md.
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("f14_common", HERE / "f14_common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
pd = c.pd
GAMES = {"signal:seed=48": "no hint", "signal:seed=48:hint2=0.3333333333": "P2 hint, t = 0",
         "signal:seed=48:hint1=0.3333333333:hint2=0.3333333333": "both hints, t = 0"}


def main():
    names = sorted({f.name.removesuffix(".gz").removesuffix(".csv").removeprefix("f14-") for f in c.RESULTS.glob("f14-t05-*.csv*")})
    d = c.scored(c.finals(c.lab_runs(names), 5000))
    rules = [r for r in ("UCF", "FLIP", "GROWOFF", "APC5", "APC9", "MIREL") if r in set(d.rule)]
    out = ["# Topic 05's irrelevant split under topic 14's follow-up rules", "", "Written by `analysis/f14_t05.py` (see its docstring). "
           "Scores: log10 min(average, last iterate) NashConv at 5,000, floored at 2e-15 x range (rel2); 5 scaled copies each.", "",
           "| Rule | " + " | ".join(GAMES.values()) + " | Split worse than no hint in every copy |", "|---|" + "---|" * (len(GAMES) + 1)]
    for r in rules:
        cells = [c.spread(d, r, g) for g in GAMES]
        x = d[d.rule == r]
        base = x[x.game == "signal:seed=48"].rel2
        worse = [lab for g, lab in GAMES.items() if g != "signal:seed=48" and len(base) and x[x.game == g].rel2.min() > base.max() + c.TOL]
        out.append(f"| {r} | " + " | ".join(cells) + f" | {', '.join(worse) or 'neither'} |")
    (c.RESULTS / "f14-t05.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
