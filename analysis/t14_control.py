"""Topic 14 analysis: symmetric control, Kesten-style growth, FREE from history, the hand
exemption

    python analysis/t14_control.py

Reads results/t14-*.csv (experiments/t14_control.py) and the E16-E19 runs it compares
against, writes results/t14-tables.md and gzips the raw result files. Scores are log10 of the
better of the average (or restart point) and the last iterate, floored at -15, as in E15-E19;
ratios are geometric means of NashConv.

single   the sensitive seven and duel:seed=53 at 50,000: per game, with restarts
r9m      leduc:ranks=9+mistake:10:0.5 at 50,000: every rule, with its restarts and longest gap
hard     the 14 hard games at 100,000
stalled  E11's 69 stalled games at 50,000: GROW and SYM_UCF against UCF and UNDO, and the
         freeze count (P3): a game is frozen under a rule if it ends 10 times or more behind
         the reference and its score moves less than an order between 5,623 and 50,000.
         The same count for E18's PMU against UNDO checks the definition (E18 reported 12).
big      E11's six big games at E12's budgets: FREEH against UCF and UNDO
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e19_analysis", HERE / "e19.py")
e19a = importlib.util.module_from_spec(spec)
sys.modules["e19_analysis"] = e19a
spec.loader.exec_module(e19a)
e18a, e15a = e19a.e18a, e19a.e15a
sys.path.insert(0, str(HERE.parent / "experiments"))
spec = importlib.util.spec_from_file_location("t14_experiment", HERE.parent / "experiments" / "t14_control.py")
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)

RESULTS = e15a.RESULTS
GP, UNDO, UC, UCF = e19a.GP, e19a.UNDO, e19a.UC, e19a.FREES[0]
assert UCF == x.UCF and UNDO == x.UNDO and UC == x.UC
PMU = e18a.PMU
NEW = {x.SYM_U: "SYM_U (UNDO + sym)", x.SYM_UC: "SYM_UC (UC + sym)", x.SYM_UCF: "SYM_UCF (UCF + sym)", x.GROW: "GROW (UCF + grow 8/10 x1.5)",
       x.FREEH: "FREEH (UC + k below 1e-3 for 20)", x.FREEHG: "FREEHG (UC + g below 1e-3 for 20)", x.EXEMPT: "EXEMPT (UCF, g 0.1-0.2 at 7,000 uncapped)",
       x.GROW2: "GROW2 (UCF + grow 10/10 x1.25, exploratory)"}
e15a.NAMES.update(NEW)
e15a.NAMES[UCF] = "UCF"
PACKED = ["t14-flips.csv", "t14-single.csv", "t14-single-events.csv", "t14-r9m.csv", "t14-r9m-events.csv", "t14-hard.csv",
          "t14-stalled-grow.csv", "t14-stalled-sym.csv", "t14-big.csv", "t14-big-events.csv", "t14-grow2-hard.csv", "t14-grow2-single.csv",
          "t14-stalled-grow2.csv"]
csv = e18a.csv


def restarts(events, game, rule):
    """the steps of every restart (to the average or the extrapolated point)"""
    if events is None:
        return []
    e = events[(events.game == game) & (events.rule == rule) & events.kind.isin(["average", "extrapolated"])]
    return e.step.tolist()


def gap_text(steps):
    if not steps:
        return "0", "", ""
    gaps = np.diff([0] + steps)
    i = int(np.argmax(gaps))
    return str(len(steps)), f"{steps[-1]:,}", f"{gaps[i]:,} (to {steps[i]:,})"


def single(out):
    out += ["## The sensitive seven and duel:seed=53 at 50,000", ""]
    rules = [GP, UNDO, UC, UCF, x.SYM_U, x.SYM_UC, x.SYM_UCF, x.GROW, x.FREEH, x.GROW2]
    d = e15a.scored(["e16-long.csv", "e17-long.csv", "e18-uc-long.csv", "e19-free.csv", "t14-single.csv", "t14-grow2-single.csv", "t14-grow2-hard.csv"])
    budgets = {g: 50_000 for g in x.SENSITIVE + ["duel:seed=53"]}
    q = e15a.at_budget(d, budgets, rules)
    e15a.per_game(out, q, budgets)
    ev = pd.concat([v for v in (csv("e19-free-events.csv"), csv("t14-single-events.csv")) if v is not None])
    out += ["Restarts under each new rule (and UCF): count, last, longest gap.", "", "| Game | Rule | Restarts | Last | Longest gap |", "|---|---|---|---|---|"]
    for game in budgets:
        for rule in [UCF, x.SYM_U, x.SYM_UC, x.SYM_UCF, x.GROW, x.FREEH]:
            n, last, gap = gap_text(restarts(ev, game, rule))
            out.append(f"| `{game}` | {e15a.NAMES[rule]} | {n} | {last} | {gap} |")
    out.append("")
    return q


def r9m(out):
    out += ["## leduc:ranks=9+mistake:10:0.5 at 50,000", ""]
    rules = [GP, UNDO, UC, UCF, x.SYM_U, x.SYM_UC, x.SYM_UCF, x.GROW, x.FREEH, x.FREEHG, x.EXEMPT]
    d = e15a.scored(["e16-fresh.csv", "e17-fresh.csv", "e17-fresh-undo.csv", "e18-uc-fresh.csv", "e19-free-big.csv", "t14-r9m.csv"])
    ev = pd.concat([v for v in (csv("e17-fresh-undo-events.csv"), csv("e18-uc-fresh-events.csv"), csv("e19-free-big-events.csv"),
                                csv("t14-r9m-events.csv")) if v is not None])
    out += ["| Rule | log10 at 7,000 | at 20,000 | at 50,000 | Restarts | Last | Longest gap |", "|---|---|---|---|---|---|---|"]
    for rule in rules:
        y = d[(d.game == x.R9M) & (d.rule == rule)]
        if not len(y):
            continue
        n, last, gap = gap_text(restarts(ev, x.R9M, rule))
        out.append(f"| {e15a.NAMES[rule]} | {e15a.e14a.at(y, 7000):.2f} | {e15a.e14a.at(y, 20_000):.2f} | {e15a.e14a.at(y, 50_000):.2f} | {n} | {last} | {gap} |")
    out.append("")


def hard(out):
    out += ["## The 14 hard games at 100,000", ""]
    rules = [GP, UNDO, UC, UCF, x.SYM_U, x.SYM_UCF, x.GROW, x.FREEH, x.GROW2]
    d = e15a.scored(["e15-hard.csv", "e16-hard.csv", "e17-hard.csv", "e18-uc-hard.csv", "e19-free-hard.csv", "t14-hard.csv", "t14-grow2-hard.csv"])
    budgets = {g: 100_000 for g in dict.fromkeys(e15a.e12a.e12.HARD)}
    q = e15a.at_budget(d, budgets, rules)
    e15a.table(out, q, "**At 100,000 iterations**", (UNDO, UCF))
    e15a.per_game(out, q, budgets)


def frozen(d, games, rule, reference):
    """games where `rule` ends 10x or more behind `reference` at 50,000 and moves less than
    an order between 5,623 and 50,000"""
    rows = []
    for game in games:
        a, b = d[(d.game == game) & (d.rule == rule)], d[(d.game == game) & (d.rule == reference)]
        if not len(a) or not len(b) or a.steps.max() < 49_995 or b.steps.max() < 49_995:
            continue
        end, early, ref = e15a.e14a.at(a, 50_000), e15a.e14a.at(a, 5623), e15a.e14a.at(b, 50_000)
        rows.append(dict(game=game, end=end, early=early, ref=ref, behind=end - ref >= 1, frozen=(end - ref >= 1) and (early - end < 1)))
    return pd.DataFrame(rows)


def stalled(out):
    out += ["## E11's 69 stalled games at 50,000", ""]
    games = sorted(set(e15a.read("e13-long.csv").game))
    rules = [GP, UNDO, UC, UCF, PMU, x.GROW, x.SYM_UCF, x.GROW2]
    e15a.NAMES.setdefault(PMU, "PMU")
    d = e15a.scored(["e15-long.csv", "e16-long.csv", "e17-long.csv", "e18-pmu-long.csv", "e18-uc-long.csv", "e19-free-long.csv",
                     "t14-stalled-grow.csv", "t14-stalled-sym.csv", "t14-stalled-grow2.csv"])
    q = e15a.at_budget(d, {g: 50_000 for g in games}, rules)
    e15a.table(out, q, "**At 50,000 iterations**", (UNDO, UCF))
    out += ["Frozen: 10 times or more behind the reference at 50,000 and moving less than an order between 5,623 and 50,000.", "",
            "| Rule | Reference | Games | 10x behind | Frozen | Frozen games |", "|---|---|---|---|---|---|"]
    for rule, ref in [(PMU, UNDO), (x.GROW, UCF), (x.GROW, UNDO), (x.SYM_UCF, UCF), (x.GROW2, UCF)]:
        f = frozen(d, games, rule, ref)
        if not len(f):
            continue
        names = ", ".join(f"`{g}` ({e:.1f} vs {r:.1f})" for g, e, r in f[f.frozen][["game", "end", "ref"]].itertuples(index=False))
        out.append(f"| {e15a.NAMES[rule]} | {e15a.NAMES[ref]} | {len(f)} | {int(f.behind.sum())} | {int(f.frozen.sum())} | {names} |")
    out.append("")
    for rule in (x.GROW, x.SYM_UCF, x.GROW2):
        if q[rule].notna().sum() < len(games):
            continue
        better = q[rule] - q[UCF]
        ahead = ", ".join(f"`{g}` ({q.loc[g, UCF]:.2f} to {q.loc[g, rule]:.2f})" for g in better.index[better <= -1])
        out += [f"{e15a.NAMES[rule]} against UCF game by game: {int((better <= -1).sum())} games an order or more ahead ({ahead}), "
                f"{int((better >= 1).sum())} an order or more behind.", ""]


def big(out):
    out += ["## E11's six big games at E12's budgets", ""]
    rules = [UNDO, UC, UCF, x.FREEH]
    d = e15a.scored(["e18-big.csv", "e18-uc-big.csv", "e19-free-bigsix.csv", "t14-big.csv"])
    budgets = e15a.e14a_big_budgets()
    q = e15a.at_budget(d, budgets, rules)
    e15a.table(out, q, "**At their budgets**", (UNDO, UCF))
    e15a.per_game(out, q, budgets)


def main():
    out = ["# Topic 14 tables", "", "Written by `analysis/t14_control.py`. " + " ".join(__doc__.split("\n\n", 2)[2].split()), ""]
    for part, needs in [(single, "t14-single.csv"), (r9m, "t14-r9m.csv"), (hard, "t14-hard.csv"), (stalled, "t14-stalled-grow.csv"), (big, "t14-big.csv")]:
        if csv(needs) is not None:
            part(out)
    (RESULTS / "t14-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "t14-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
