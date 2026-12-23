"""Topic 20, the wider test of /fitskip against UCF: results/t20-fitskip.md

    python analysis/t20_fitskip.py

Reads results/t20-big4, t20-long69 and t20-halfb (experiments/t20_fitskip.py) and UCF's stored copies
as analysis/n10_tables.py assembles them; its comparisons, floors and bands too.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import n10_tables as t10  # noqa: E402

a16, fc, nb = t10.a16, t10.fc, t10.nb
spec = importlib.util.spec_from_file_location("t20_fitskip_runs", ROOT / "experiments" / "t20_fitskip.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
nb.NAMES[F.FITSKIP] = "FITSKIP"
FIRST3 = ["duel:seed=24", "leduc:bets=2-2", "signal:seed=554+mistake:30:1:257"]
out = ["# `/fitskip` against UCF", "", "Written by `analysis/t20_fitskip.py`. FITSKIP is `" + F.FITSKIP + "`.", ""]


def there(name):
    return fc.source(name).exists()


def big4():
    d = pd.read_csv(F.nr.result_file("t20-big4.csv"))
    d["best"] = d[["nash_conv", "nash_conv_last"]].min(axis=1)
    d["arm"] = np.where(d.rule == F.FITSKIP, "FITSKIP", "UCF")
    d["base"] = d.game.str.split(r"\+scale:", regex=True).str[0]
    e = d.sort_values("steps").groupby(["base", "arm", "game"]).last().reset_index()
    e["score"] = np.log10(e.best.clip(lower=1e-12))
    out.extend(["## Part 1: the four large games, copies 11 to 15", "",
                "Score: log10 of the better of the answer and the last iterate at the run's end, 1e-12 at the lowest (runs end there). In brackets the iteration a solved copy ended at.", "",
                "| Game | Budget | Rule | solved | scores by copy (iteration) | median | FITSKIP's median less UCF's |", "|---|---|---|---|---|---|---|"])
    for g, steps in F.BIG4.items():
        med = {}
        for a in ("UCF", "FITSKIP"):
            x = e[(e.base == g) & (e.arm == a)].sort_values("game")
            if x.empty:
                continue
            med[a] = x.score.median()
            cells = ", ".join(f"{s:.1f} ({int(n):,})" if s <= -12 else f"{s:.1f}" for s, n in zip(x.score, x.steps))
            gap = f"{med['FITSKIP'] - med['UCF']:+.2f}" if len(med) == 2 else ""
            out.append(f"| `{g}` | {steps:,} | {a} | {(x.score <= -12).sum()} of {len(x)} | {cells} | {med[a]:.2f} | {gap} |")
    out.append("")
    out.extend(["Median over the copies of the score at fixed iterations (a solved run keeps -12):", ""])
    marks = [2_500, 5_000, 7_500, 10_000, 15_000, 20_000, 30_000, 50_000, 75_000, 100_000]
    out.extend(["| Game | Rule | " + " | ".join(f"{m:,}" for m in marks) + " |", "|---|---|" + "---|" * len(marks)])
    for g, steps in F.BIG4.items():
        for a in ("UCF", "FITSKIP"):
            x = d[(d.base == g) & (d.arm == a)]
            if x.empty:
                continue
            cells = []
            for m in marks:
                y = x[x.steps <= m].sort_values("steps").groupby("game").best.last().clip(lower=1e-12)
                cells.append(f"{np.log10(y).median():.1f}" if m <= steps else "")
            out.append(f"| `{g}` | {a} | " + " | ".join(cells) + " |")
    out.append("")


def pooled():
    if there("t20-long69.csv"):
        st = fc.stalled()
        d = a16.frame([t10.data_69(), t10.new_runs("t20-long69.csv", 50_000)])
        out.extend(["## Part 2: the 69 stalled games", ""])
        out.extend(t10.section(d, [("the 69", st), ("without the first step's three", [g for g in st if g not in FIRST3])], "FITSKIP", "UCF", 50_000) or [])
        out.extend(["", "Against UCF's copies with topic 10's five precise ones added on 16 games:", ""])
        out.extend(t10.section(d, [("the 69", st), ("without the first step's three", [g for g in st if g not in FIRST3])], "FITSKIP", "UCF, pooled", 50_000) or [])
        out.extend(["", "The first step's three games (rel2, log10):", ""] + a16.per_game_rows(d, FIRST3, ["UCF", "FITSKIP"]) + [""])
    if there("t20-halfb.csv"):
        b = fc.halves()[1]
        d = a16.frame([t10.data_b(), t10.new_runs("t20-halfb.csv", 5_000)])
        out.extend(["## Part 2: half B of the 192", ""])
        out.extend(t10.section(d, [("half B", b), ("without the 69", [g for g in b if g not in set(fc.stalled())])], "FITSKIP", "UCF", 5_000) or [])


big4()
pooled()
(ROOT / "results" / "t20-fitskip.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
