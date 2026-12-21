"""Topic 14 follow-up 2 (P7): APCFR+'s alpha in place of the projected gain's hold on the guess,
inside UCF

    python analysis/f14_apc.py

APC:A = pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001/apc:A + T: the pace, its
undo, the cap and FREE read the gain's g as in UCF, but the guess is scaled by 1 / (1 + alpha)
alone (alpha's |dR|^2 taken before the pace rescales the sums).

  screen   half A at 5,000: APC:5 and APC:9 on 2 copies (results/f14-apcA.csv) against UCF's five
           shifted copies (results/rep-mixed.csv.gz); the AMAX with the lower ratio to UCF goes on
  half B   the chosen APC on 5 copies (f14-apcB-A.csv) against UCF (rep-mixed)
  sens7    E18's sensitive seven at 50,000, 5 copies (f14-apcsens-A.csv) against UCF's five
           copies on the same scales (topic 09's results/f09-sens-run-*.csv, precise: like with like)
  61       the 61 cheaper stalled games at 50,000, one copy (f14-apc61-A.csv; scaled down from 2
           after the screen) against UCF's five
           shifted copies (rep-stalled61-ucf+uc+undo-1.csv.gz)
  signal:9 signal:seed=9 at 100,000: UCF and the chosen APC on 8 copies each (f14-sig9-A.csv)
P7 as written: within 1.5x of UCF on half B and the 69 (here the 61), and better on the sensitive
seven, with signal:seed=9 at -7 or better; against: worse on the sensitive seven.

Writes results/f14-apc.md.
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


def halves():
    shuffled = sorted(c.rep_shift.mixed())
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def main():
    A, B = halves()
    ucf_mixed = c.rep_rows("rep-mixed.csv", rules={"ucf"})
    out = ["# Topic 14 follow-up 2: APCFR+'s alpha in place of the gain's hold on the guess, inside UCF", "",
           "Written by `analysis/f14_apc.py` (methods in its docstring). Scores: log10 min(average, last iterate) NashConv at the "
           "budget, floored at 2e-15 x range (rel2). UCF's copies: shifted payoffs, plain scoring (rep-*) or scaled, precise (f09-sens); "
           "APC's: scaled, precise.", ""]
    screen = c.scored(c.pd.concat([c.finals(c.lab_runs(["apcA"]), 5000), ucf_mixed], ignore_index=True))
    out += ["## Screen on half A at 5,000", ""] + c.RATIO_HEAD
    best = None
    for a in ("APC5", "APC9"):
        r = c.compare(screen, a, "UCF", A)
        out.append(c.ratio_row(f"{a} / UCF, half A", r))
        if best is None or r["ratio"] < best[1] - 1e-12:
            best = (a, r["ratio"])
    chosen = best[0]
    amax = chosen.removeprefix("APC")
    out += ["", f"Chosen: **{chosen}** (lower ratio to UCF on half A).", ""]
    if c.source(f"f14-apcdiag-{chosen.removeprefix('APC')}.csv").exists():
        diag = c.scored(c.pd.concat([c.finals(c.lab_runs([f"apcdiag-{chosen.removeprefix('APC')}"]), 5000), screen], ignore_index=True))
        out += ["Diagnostics on half A (one copy each, the game itself): NOGUESS is UCF with the gain's hold on the guess off and nothing "
                f"in its place (full prediction); {chosen}-alone is `pdcfr+/apc:{chosen.removeprefix('APC')}` + T, APCFR+'s alpha without UCF's gain and pace.", ""]
        out += c.RATIO_HEAD
        for a, b in ((chosen, "NOGUESS"), ("NOGUESS", "UCF"), (f"{chosen}-alone", "UCF"), (chosen, f"{chosen}-alone")):
            out.append(c.ratio_row(f"{a} / {b}, half A", c.compare(diag, a, b, A)))
        out.append("")
    tag = f"-{amax}"
    have = lambda n: c.source(f"f14-{n}{tag}.csv").exists()  # noqa: E731
    if have("apcB"):
        d = c.scored(c.pd.concat([c.finals(c.lab_runs([f"apcB{tag}"]), 5000), ucf_mixed], ignore_index=True))
        r = c.compare(d, chosen, "UCF", B)
        out += ["## Half B at 5,000 (96 games)", ""] + c.RATIO_HEAD + [c.ratio_row(f"{chosen} / UCF, half B", r), ""]
        out += [f"Lost in every copy: {', '.join(f'`{g}`' for g in r['lose']) or 'none'}; won in every copy: {', '.join(f'`{g}`' for g in r['win']) or 'none'}.", ""]
    if have("apcsens"):
        d = c.scored(c.pd.concat([c.finals(c.lab_runs([f"apcsens{tag}"]), 50_000), c.f09_sens(("UCF",))], ignore_index=True))
        games = c.rep_shift.SENSITIVE
        r = c.compare(d, chosen, "UCF", games)
        out += ["## The sensitive seven at 50,000 (5 copies each, same scales)", ""] + c.RATIO_HEAD + [c.ratio_row(f"{chosen} / UCF, sensitive seven", r), ""]
        out += [f"| Game | {chosen}: lowest / median / highest (copies) | UCF | Outcome |", "|---|---|---|---|"]
        for g in games:
            o = "win in every copy" if g in r["win"] else "loss in every copy" if g in r["lose"] else "depends on the copy"
            out.append(f"| `{g}` | {c.spread(d, chosen, g)} | {c.spread(d, 'UCF', g)} | {o} |")
        out.append("")
    if have("apc61"):
        d = c.scored(c.pd.concat([c.finals(c.lab_runs([f"apc61{tag}"]), 50_000),
                                  c.rep_rows("rep-stalled61-ucf+uc+undo-1.csv", rules={"ucf"}, steps=50_000)], ignore_index=True))
        r = c.compare(d, chosen, "UCF")
        out += ["## The 61 cheaper stalled games at 50,000 (APC one copy, the game itself; UCF 5)", ""] + c.RATIO_HEAD + [c.ratio_row(f"{chosen} / UCF, the 61", r), ""]
        out += [f"| Game | {chosen} | UCF | Outcome |", "|---|---|---|---|"]
        for g in sorted(set(r["win"]) | set(r["lose"]) | set(r["ten_every"]) | set(r["ten_b_every"]) | set(r["ten_median"]) | set(r["ten_b_median"])):
            o = "win in every copy" if g in r["win"] else "loss in every copy" if g in r["lose"] else "depends on the copy"
            out.append(f"| `{g}` | {c.spread(d, chosen, g)} | {c.spread(d, 'UCF', g)} | {o} |")
        out.append("")
    if have("sig9"):
        d = c.scored(c.finals(c.lab_runs([f"sig9{tag}"]), 100_000))
        out += ["## signal:seed=9 at 100,000 (8 copies each; results/f14-sig9" + tag + ".csv)", "",
                "| Rule | lowest / median / highest (copies), rel2 | average alone, rel2 | copies at -7 or better |", "|---|---|---|---|"]
        for rule in ("UCF", chosen):
            x = d[d.rule == rule]
            out.append(f"| {rule} | {c.spread(d, rule, 'signal:seed=9')} | {c.spread(d, rule, 'signal:seed=9', 'avg_rel2')} | {int((x.rel2 <= -7).sum())} of {len(x)} |")
        r = c.compare(d, chosen, "UCF", ["signal:seed=9"])
        out += ["", f"{chosen} {'wins' if r['win'] else 'loses' if r['lose'] else 'neither wins nor loses'} in every copy against UCF.", ""]
    (c.RESULTS / "f14-apc.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
