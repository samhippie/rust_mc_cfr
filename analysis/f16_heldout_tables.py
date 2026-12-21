"""Topic 16 follow-up 3: UCF against the published rules on held-out games

    python analysis/f16_heldout_tables.py screen   # the 10 screen games: writes results/f16-ho-chosen.txt
    python analysis/f16_heldout_tables.py          # writes results/f16-heldout-tables.md

Games: results/f16-heldout-games.csv (experiments/f16_heldout.py; 30 games drawn with E4's generators
and transforms from seeds no earlier game used, 20 to 20,000 nodes, not degenerate; 10 screen games,
20 report games, fixed before any run). Budget 50,000 for every rule.

Screen (results/f16-hos.csv, 2 copies: the game scaled by 1 and 1 + 1e-10): each published rule's
main parameter at three values: Restarted PCFR+'s fraction (0.25, 1/e, 1/2), the guess weight theta
of SAPCFR+ with PDCFR+'s discount (1/6, 1/3, 2/3) and APCFR+'s alpha_max (3, 5, 9). The choice is
the value with the best mean rel2 score over the 10 games and their copies; the published value
(1/2, 1/3, 5) is kept when it is within 1.25x (0.097 in log10) of the best.

Report (results/f16-hor.csv, the 20 report games): UCF on 5 copies (K = 1, 1 +- 1e-10, 1 +- 2e-10);
R/sparse, Restarted PCFR+ at 1/2 and 1/e, SAPCFR+ with PDCFR+'s discount (theta 1/3), APCFR+ (alpha_max
5) and the screen's choices on 2 copies. Scores: log10 min(answer, last iterate) NashConv at 50,000
(precise), floored at rel2 (2e-15 x range, the decision floor) and abs (1e-15); ratios as
analysis/rep2_tables.py (geometric mean over games; 5-95% band over 20,000 draws of one copy per game
and rule; wins and losses in every copy by more than 0.01 in log10).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_common as fc  # noqa: E402

THIRD = "0.3333333333"
UCF = fc.t16.UCF
RS = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
SCREEN = {"fraction": (["pcfr+/restart-avg:0.25", "pcfr+/restart-avg:0.3679", "pcfr+/restart-avg:0.5"], "pcfr+/restart-avg:0.5"),
          "theta": (["pdcfr+/guess:cur:1:0.1666666667", f"pdcfr+/guess:cur:1:{THIRD}", "pdcfr+/guess:cur:1:0.6666666667"], f"pdcfr+/guess:cur:1:{THIRD}"),
          "alpha_max": (["pcfr+/apc:3", "pcfr+/apc:5", "pcfr+/apc:9"], "pcfr+/apc:5")}
NAMES = {UCF: "UCF", RS: "R/sparse", "pcfr+/restart-avg:0.5": "Restarted PCFR+ (1/2)", "pcfr+/restart-avg:0.3679": "Restarted PCFR+ (1/e)",
         "pcfr+/restart-avg:0.25": "Restarted PCFR+ (1/4)", f"pdcfr+/guess:cur:1:{THIRD}": "SAPCFR+ with PDCFR+'s discount (theta 1/3)",
         "pdcfr+/guess:cur:1:0.1666666667": "SAPCFR+ with PDCFR+'s discount (theta 1/6)",
         "pdcfr+/guess:cur:1:0.6666666667": "SAPCFR+ with PDCFR+'s discount (theta 2/3)",
         "pcfr+/apc:5": "APCFR+ (alpha_max 5)", "pcfr+/apc:3": "APCFR+ (alpha_max 3)", "pcfr+/apc:9": "APCFR+ (alpha_max 9)"}
TIE = np.log10(1.25)


def games():
    d = fc.read("f16-heldout-games.csv")
    return list(d[d.role == "screen"].game), list(d[d.role == "report"].game), d


def screen():
    sg, _, _ = games()
    d = fc.finals(fc.read("f16-hos.csv"), 50_000)
    d = d[d.game.isin(sg)]
    rows = ["| parameter | rule | games | mean score rel2 | mean score abs | gm ratio over UCF (rel2) |", "|---|---|---|---|---|---|"]
    chosen = {}
    for p, (rules, default) in SCREEN.items():
        means = {}
        for r in rules:
            per = d[d.rule == r].groupby("game")[["rel2", "abs"]].mean()
            means[r] = per.rel2.mean()
            c = fc.compare(d, sg, r, UCF, "rel2")
            rows.append(f"| {p} | `{r}` | {len(per)} | {per.rel2.mean():.3f} | {per['abs'].mean():.3f} | {fc.fmt_ratio(c)} |")
        best = min(means.values())
        chosen[p] = default if means[default] <= best + TIE else min(means, key=means.get)
    for r in (UCF, RS):
        per = d[d.rule == r].groupby("game")[["rel2", "abs"]].mean()
        rows.append(f"| - | `{r}` | {len(per)} | {per.rel2.mean():.3f} | {per['abs'].mean():.3f} | |")
    return rows, chosen


def main():
    out = ["# Topic 16 follow-up 3: a held-out check of UCF against the published rules", "",
           "Written by `analysis/f16_heldout_tables.py`. " + " ".join(__doc__.split("\n\n")[1:4]).replace("\n", " "), ""]
    rows, chosen = screen()
    if sys.argv[1:2] == ["screen"]:
        (fc.RESULTS / "f16-ho-chosen.txt").write_text("".join(f"{k}={v}\n" for k, v in chosen.items()), encoding="utf-8")
        print("\n".join(rows))
        print(chosen)
        return
    sg, rg, info = games()
    out += ["## Screen, the 10 screen games (results/f16-hos.csv)", ""] + rows + ["",
            "Chosen: " + ", ".join(f"{k} `{v}`" for k, v in chosen.items()) + " (results/f16-ho-chosen.txt)", ""]
    d = fc.finals(fc.read("f16-hor.csv"), 50_000)
    d = d[d.game.isin(rg)]
    rules = list(dict.fromkeys([RS, "pcfr+/restart-avg:0.5", "pcfr+/restart-avg:0.3679", f"pdcfr+/guess:cur:1:{THIRD}", "pcfr+/apc:5"]
                               + list(chosen.values())))
    out += ["## Report, the 20 report games (results/f16-hor.csv)", "",
            "| rule | floor | games | copies (rule / UCF) | gm ratio over UCF (5-95% band) | draws with the rule ahead | "
            "rule wins in every copy | loses in every copy | depends on the copy | rule 10x behind in every copy |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for r in rules:
        for floor in fc.FLOORS:
            c = fc.compare(d, rg, r, UCF, floor)
            if c is None:
                continue
            res[(r, floor)] = c
            out.append(f"| {NAMES.get(r, r)} | {floor} | {c['n']} | {fc.copies_per_game(d, r, rg)} / {fc.copies_per_game(d, UCF, rg)} | "
                       f"{fc.fmt_ratio(c)} | {c['p']:.0%} | {c['win']} | {c['lose']} | {c['dep']} | {c['ten_a']} |")
    out.append("")
    # per game, rel2: UCF's copies and each rule's mean
    piv = d.groupby(["game", "rule"]).rel2.agg(["min", "median", "max"]).reset_index()
    out += ["### Per game (rel2; UCF lowest / median / highest copy; the others' median of 2)", "",
            "| game | nodes | UCF | " + " | ".join(NAMES.get(r, r) for r in rules) + " |", "|---|---|---|" + "---|" * len(rules)]
    nodes = info.set_index("game").nodes
    for g in rg:
        x = piv[piv.game == g].set_index("rule")
        u = x.loc[UCF] if UCF in x.index else None
        cells = [f"{u['min']:.2f} / {u['median']:.2f} / {u['max']:.2f}" if u is not None else "-"]
        cells += [f"{x.loc[r, 'median']:.2f}" if r in x.index else "-" for r in rules]
        out.append(f"| `{g}` | {nodes[g]} | " + " | ".join(cells) + " |")
    out.append("")
    # secondary: the same runs read at earlier checkpoints (4 a decade: 5,623 and 10,000), where fewer games are at the floor
    raw = fc.read("f16-hor.csv")
    out += ["### The same runs at earlier checkpoints (secondary; rel2)", "",
            "| rule | at 5,623: gm ratio over UCF (band) | games at the floor, rule / UCF median copy | at 10,000 | at 50,000 |", "|---|---|---|---|---|"]
    early = {}
    for budget in (5623, 10_000):
        e = fc.finals(raw, budget)
        early[budget] = e[e.game.isin(rg)]
    for r in rules:
        cells = []
        for budget in (5623, 10_000):
            e = early[budget]
            c = fc.compare(e, rg, r, UCF, "rel2")
            if budget == 5623:
                lo = np.log10(2e-15 * e.set_index("game")["range"].groupby(level=0).first())
                at_r = (e[e.rule == r].groupby("game").rel2.median() <= lo.reindex(e[e.rule == r].game.unique()) + 1e-9).sum()
                at_u = (e[e.rule == UCF].groupby("game").rel2.median() <= lo.reindex(e[e.rule == UCF].game.unique()) + 1e-9).sum()
                cells += [fc.fmt_ratio(c), f"{at_r} / {at_u}"]
            else:
                cells.append(fc.fmt_ratio(c))
        cells.append(fc.fmt_ratio(res.get((r, "rel2"))))
        out.append(f"| {NAMES.get(r, r)} | " + " | ".join(cells) + " |")
    lo50 = np.log10(2e-15 * d.set_index("game")["range"].groupby(level=0).first())
    floor50 = {r: int((d[d.rule == r].groupby("game").rel2.median() <= lo50.reindex(d[d.rule == r].game.unique()) + 1e-9).sum()) for r in rules + [UCF]}
    out += ["", "Games at the rel2 floor at 50,000 (median copy): " + ", ".join(f"{NAMES.get(r, r)} {n}" for r, n in floor50.items()) + " (of 20).", ""]
    # the published rules only (not R/sparse, which is the lab's)
    pub = [r for r in rules if r != RS]
    out += ["## Verdict lines", ""]
    for floor in fc.FLOORS:
        near = min(pub, key=lambda r: res[(r, floor)]["allmean"] if (r, floor) in res else np.inf)
        c = res.get((near, floor))
        if c:
            out.append(f"- {floor}: nearest published rule {NAMES.get(near, near)} at {fc.fmt_ratio(c)} x UCF on the 20; every published "
                       f"rule's ratio: " + ", ".join(f"{NAMES.get(r, r)} {10 ** res[(r, floor)]['allmean']:.3g}" for r in pub if (r, floor) in res))
    out.append("")
    (fc.RESULTS / "f16-heldout-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
