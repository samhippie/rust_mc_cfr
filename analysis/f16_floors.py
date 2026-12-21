"""Topic 16 follow-up 5: floors scaled per infoset

    python analysis/f16_floors.py screen   # half A: writes results/f16-fu5-chosen.txt
    python analysis/f16_floors.py          # writes results/f16-floors.md (screen and half B)

The reach-scaled floor's unit at an infoset is the payoff range times the infoset's counterfactual
reach in its latest pass (chance's and the other player's reach, summed over the infoset's
histories): the size the infoset's counterfactual regrets have. MI-SPCFR+'s floor is count x unit /
ETA (count: iterations, or with `local` the infoset's own updates); Smooth PCFR+'s is K x unit. The
last-pass versions (topic 14) use the L1 size of the regrets the infoset's last pass added
(`/mi:...:rel`), or for Smooth the largest such size so far (`/chop:K` without `:abs`).

Screen (half A at 5,000, 2 copies, results/f16-fu5a.csv): pcfr+/mi:ETA:reach and
pcfr+/mi:ETA:local:reach at ETA 1, 100, 10000, and pcfr+/chop:K:reach at K 0.001, 0.01, 0.1. Each
family's choice is the level with the best mean rel2 score over half A's games and copies; a level
within 1.25x (0.097 in log10) of the best that is larger (a stronger floor: smaller ETA or larger K)
is preferred, so the floor is kept where it costs nothing.

Report (half B at 5,000, 2 copies, results/f16-fu5b.csv): the chosen levels, MI at ETA 1 with the
reach unit (the published eta), the last-pass versions at the same levels and PCFR+.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_common as fc  # noqa: E402

SCREEN = {"mi": ["1", "100", "10000"], "mi_local": ["1", "100", "10000"], "chop": ["0.1", "0.01", "0.001"]}  # strongest floor first
TIE = np.log10(1.25)


def rule_of(family, level, scale="reach"):
    if family == "chop":
        return f"pcfr+/chop:{level}:reach" if scale == "reach" else f"pcfr+/chop:{level}"
    local = family == "mi_local"
    return "pcfr+/mi" + ("" if level == "1" else f":{level}") + (":local" if local else "") + f":{scale}"


def screen_table():
    a, _ = fc.halves()
    d = fc.finals(fc.read("f16-fu5a.csv"), 5000)
    d = d[d.game.isin(a)]
    rows = ["| family | level | rule | games | mean score rel2 | mean score abs |", "|---|---|---|---|---|---|"]
    chosen = {}
    for fam, levels in SCREEN.items():
        means = {}
        for lv in levels:
            x = d[d.rule == rule_of(fam, lv)]
            per = x.groupby("game")[["rel2", "abs"]].mean()
            means[lv] = per.rel2.mean()
            rows.append(f"| {fam} | {lv} | `{rule_of(fam, lv)}` | {len(per)} | {per.rel2.mean():.3f} | {per['abs'].mean():.3f} |")
        best = min(means.values())
        chosen[fam] = next(lv for lv in levels if means[lv] <= best + TIE)
    return rows, chosen


def main():
    out = ["# Topic 16 follow-up 5: floors scaled per infoset", "", "Written by `analysis/f16_floors.py`. " +
           " ".join(__doc__.split("\n\n")[2:5]).replace("\n", " "), ""]
    rows, chosen = screen_table()
    if sys.argv[1:2] == ["screen"]:
        (fc.RESULTS / "f16-fu5-chosen.txt").write_text("".join(f"{k}={v}\n" for k, v in chosen.items()), encoding="utf-8")
        print("\n".join(rows))
        print(chosen)
        return
    out += ["## Screen, half A at 5,000 (results/f16-fu5a.csv, 2 copies)", ""] + rows + ["",
            "Chosen: " + ", ".join(f"{k} {v}" for k, v in chosen.items()) + " (results/f16-fu5-chosen.txt)", ""]
    _, b = fc.halves()
    d = fc.finals(fc.read("f16-fu5b.csv"), 5000)
    report = [("MI-SPCFR+, reach unit, ETA 1 (published eta)", rule_of("mi", "1")),
              (f"MI-SPCFR+, reach unit, ETA {chosen['mi']} (screened)", rule_of("mi", chosen["mi"])),
              (f"MI-SPCFR+ local count, reach unit, ETA {chosen['mi_local']} (screened)", rule_of("mi_local", chosen["mi_local"])),
              (f"Smooth PCFR+, reach unit, K {chosen['chop']} (screened)", rule_of("chop", chosen["chop"])),
              ("MI-SPCFR+ local count, last-pass unit, ETA 1 (topic 14's)", rule_of("mi_local", "1", "rel")),
              (f"MI-SPCFR+, last-pass unit, ETA {chosen['mi']}", rule_of("mi", chosen["mi"], "rel")),
              (f"MI-SPCFR+ local count, last-pass unit, ETA {chosen['mi_local']}", rule_of("mi_local", chosen["mi_local"], "rel")),
              (f"Smooth PCFR+, regret-scaled (largest last pass so far), K {chosen['chop']}", rule_of("chop", chosen["chop"], "rel"))]
    seen = set()
    out += ["## Half B at 5,000 (results/f16-fu5b.csv, 2 copies), against PCFR+ (same copies)", "",
            "| rule | string | floor | games | gm ratio over PCFR+ (5-95% band) | wins in every copy | loses in every copy | "
            "10x behind in every copy |", "|---|---|---|---|---|---|---|---|"]
    verdict = []
    for name, r in report:
        if r in seen:
            continue
        seen.add(r)
        for floor in fc.FLOORS:
            c = fc.compare(d, b, r, "pcfr+", floor)
            if c is None:
                out.append(f"| {name} | `{r}` | {floor} | 0 | | | | |")
                continue
            out.append(f"| {name} | `{r}` | {floor} | {c['n']} | {fc.fmt_ratio(c)} | {c['win']} | {c['lose']} | {c['ten_a']} |")
            if "reach" in r and r.startswith("pcfr+/mi"):
                verdict.append(f"{name}, {floor}: {fc.fmt_ratio(c)} x PCFR+ on half B ({c['n']} games)")
    out += ["", "## Verdict lines", ""] + [f"- {v}" for v in verdict] + [""]
    (fc.RESULTS / "f16-floors.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
