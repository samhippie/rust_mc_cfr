"""Topic 51, after the verdicts: the first version's five draws beside the new ones, and what the public card gives away in the games of topics 45 and 46

    python experiments/t51_after.py holes    hole factors of the five old draws -> HOME/old-holes (nothing is written in the first version's folder)
    python experiments/t51_after.py          -> added to results/t51b-tables.md, results/t51b-old-draws.csv; refuses before results/t51b-verdicts.json is there

Exploring only (amendments 20 and 24): no line, and the old draws are never pooled with the new ones. Both versions go through the same functions (t51_tables.py). The old form deals the
cards without replacement (with three cards the public one shows everything), the new form with it. Different seeds, so the two columns also differ by their games.
The old draws' holes and `share` against `plain` in raw error weren't asked for: added when the new draws had almost no holes and the old largest shape a far higher error.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t51_runs as R                                                        # first

import numpy as np
import pandas as pd

import t51_open
import t51_report
import t51_tables as T

OLD_GAMES, OLD_EQUAL = {(3, 1): 3612, (5, 1): 11180, (3, 3): 15480, (5, 3): 49880}, 50_000          # the first version's, as in results/t51-tables.md
OLD_HOLES = R.HOME / "old-holes"
MARK = "## Exploring: the old form beside the new one"


def old_runs():
    """The first version's first five draws, all they have"""
    stem, exact, draws = R.stem, R.EXACT, old_draws()
    assert draws == [46302, 11829, 35945, 83994, 59824]
    R.stem, R.EXACT = lambda seed, shape, arm: stem(seed, shape, arm, R.S.FIRST_HOME / "parts"), R.S.FIRST_HOME / "exact"
    try:
        return T.read(draws, t51_report.ARMS)
    finally:
        R.stem, R.EXACT = stem, exact


def old_draws():
    d = pd.read_csv(R.RESULTS / "t51-draws.csv", keep_default_na=False)
    return d[d.dropped == ""].seed.tolist()[:5]


def holes():
    """The old draws' hole factors, counted as the new ones"""
    meter, old, todo = R.S.Meter("old holes"), R.S.FIRST_HOME, []
    OLD_HOLES.mkdir(parents=True, exist_ok=True)
    for s in old_draws():
        for arm in ("practice", "games", "plain", "share"):
            for k in R.ARMS[arm]:
                name = f"{s}-{k[0]}-{k[1]}"
                todo.append([str(OLD_HOLES / f"{name}-{arm}.csv"), str(old / "games" / f"signal_seed_{s}_ranks_{k[0]}_cap_{k[1]}_suits_1_rounds_2_independent_0.json"), str(old / "exact" / f"{name}.pt"),
                             OLD_EQUAL if arm == "games" else OLD_GAMES[k], str(old / "parts" / f"{name}-{arm}")])
    (OLD_HOLES / "list.json").write_text(json.dumps(todo))
    environ = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", T51_CORE=str(R.CORES[0]))
    subprocess.run([R.G.TORCH, "-B", "-W", "ignore", str(R.LEARN), "many", str(OLD_HOLES / "list.json")], check=True, creationflags=R.S.IDLE, env=environ)
    meter.write()


def read_old_holes():
    keep = R.HOLES
    R.HOLES = OLD_HOLES
    try:
        return t51_report.hole_rows(old_draws())
    finally:
        R.HOLES = keep


def main():
    here = R.RESULTS / R.S.PREFIX
    assert R.S.VERSION == 2
    if not Path(f"{here}-verdicts.json").exists():
        raise SystemExit("the new verdicts aren't there: the old draws stay closed")
    old, new = old_runs(), pd.read_csv(f"{here}-runs.csv.gz")
    out = [MARK, "", "Cards without replacement (first version, stopped: with three cards the public card shows both players everything) and with it. No line, never pooled. Equal practice; bands are 90% over the draws.", ""]
    rows, kept = [], []
    r = t51_report.ratio

    def row(text, f):
        cells = []
        for form, runs in (("old", old), ("new", new)):
            for m in ("lag", "raw"):
                x = f(runs, m).dropna()
                cells.append(f"{r(x)}, {len(x)} draws")
                kept.extend(dict(what=text, form=form, measure=m, draw=s, ln=v) for s, v in x.items())
        rows.append([text, *cells])
    one = lambda n: lambda runs, m, arm="practice": T.logs(runs, m, arm)[5, n] - T.logs(runs, m, arm)[3, n]          # noqa: E731
    row("Five cards over three, both numbers of raises", T.cards)
    row("with one raise", one(1))
    row("with three raises", one(3))
    row("the same with a table", lambda runs, m: T.cards(runs, m, "table"))
    row("network over table (P3's)", lambda runs, m: T.effects(runs)["P3"][m])
    row("Three raises over one", T.raises)
    row("More games, smallest shape (old 13.8 times, new 12 times)", lambda runs, m: T.effects(runs)["P4"][m])
    out += t51_report.grid(["", "Old form, lag", "Old form, raw error", "New form, lag", "New form, raw error"], rows)
    rows = []
    for form, runs in (("old", old), ("new", new)):
        for k in T.SHAPES:
            y = runs[(runs.arm == "practice") & (runs.cards == k[0]) & (runs.raises == k[1])]
            x = np.log(y.groupby("draw").exact.first())
            geo = lambda z: math.exp(np.log(z).mean())                      # noqa: E731
            rows.append([form, t51_report.NAMES[k], y.draw.nunique(), f"{math.exp(x.mean()):.2e}", f"{x.std(ddof=1):.2f}", f"{geo(y.raw):.2e}", int((y.groupby('draw').exact.first() < T.FLOOR).sum())])
    out += t51_report.grid(["Form", "Shape", "Draws", "Exact update", "Its spread of ln", "Raw error of the network", "Draws without a lag"], rows)
    h, rows = {"old": read_old_holes(), "new": pd.read_csv(f"{here}-holes.csv.gz")}, []
    for form, x in h.items():
        x = x[x.who == "net"]
        for arm, y, shapes in (("equal games", t51_report.equal_games(x), T.SHAPES), ("plain", x[x.arm == "plain"], [R.LARGEST]), ("share", x[x.arm == "share"], [R.LARGEST])):
            for k in shapes:
                z = y[(y.cards == k[0]) & (y.raises == k[1])]
                rows.append([form, arm, t51_report.NAMES[k], f"{int((z.ln >= math.log(T.FACTOR)).sum())} of {len(z)}", r(z.groupby("draw").ln.mean()), f"{math.exp(z.ln.max()):.1f}", f"{z.rare.mean():.0f}"])
    out += ["Hole factors in both forms (network; the old draws' weren't asked for):", ""] + t51_report.grid(["Form", "Arm", "Shape", f"Runs with a factor of at least {T.FACTOR}", "Mean factor (band)", "Largest", "Rare places, mean"], rows)
    rows = []
    for form, runs in (("old", old), ("new", new)):
        x = {a: T.logs(runs, "raw", a)[R.LARGEST] for a in ("practice", "plain", "share")}
        for text, y in (("`share` over `plain` (both pull 0.027)", x["share"] - x["plain"]), ("`plain` over pull 0.1", x["plain"] - x["practice"]), ("`share` over pull 0.1", x["share"] - x["practice"])):
            rows.append([form, text, r(y), f"{int((y < 0).sum())} of {len(y)}"])
    out += ["Raw error on the largest shape (not asked for):", ""] + t51_report.grid(["Form", "", "Ratio", "Draws below 1"], rows)
    pd.DataFrame(kept).to_csv(f"{here}-old-draws.csv", index=False)
    out += t51_open.text()
    file = Path(f"{here}-tables.md")
    file.write_text(file.read_text(encoding="utf-8").split(MARK)[0].rstrip() + "\n\n" + "\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    R.G.idle()
    holes() if sys.argv[1:] == ["holes"] else main()
