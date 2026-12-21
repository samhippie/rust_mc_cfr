"""Topic 14 follow-up 4: how many infosets growth touches early (topic 07's check)

    python experiments/f14_touch.py

Topic 07 found that `gainp:10:0.6:mass` lifted 1,946 of 2,484 infosets of
leduc:ranks=9+mistake:10:0.5 in the first 50 passes, and asked that a growth or lift rule's early
reach be counted. Here: `lab cycle` (full passes, pinned lab-f14.exe) records each infoset's pace
product (the product of its pace's factors so far, 1 at the start and after each restart) after
every pass of two windows, passes 1-50 and 1,001-1,050, under UCF, GROW and GROWOFF.

Counted per window:
  grown   infosets whose pace product is above 1 after some pass of the window (only growth
          multiplies by more than the shrinks took, so this is a lower bound on the infosets
          grown in or before the window that still carry it)
  lifted  infosets whose pace product rose from one pass to the next inside the window (growth
          or a pace undo; restarts reset the product to 1 and also count)
  shrunk  infosets whose pace product fell inside the window
Games: GROW's growth wins (leduc+noise:0.1:953+skew:2:122, signal:seed=9, duel:seed=53), five of
its losses (duel:seed=24, duel:seed=64, leduc, signal:seed=19, leduc:suits=3) and topic 07's game.

Raw records on F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/touch/; writes results/f14-touch.csv
and results/f14-touch.md.
"""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import f14_runs as fr  # noqa: E402

OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/touch")
GAMES = ["leduc+noise:0.1:953+skew:2:122", "signal:seed=9", "duel:seed=53", "duel:seed=24", "duel:seed=64", "leduc", "signal:seed=19",
         "leduc:suits=3", "leduc:ranks=9+mistake:10:0.5"]
RULES = {"UCF": fr.UCF, "GROW": fr.GROW, "GROWOFF": fr.GROWOFF}
WINDOWS = {"1-50": 0, "1001-1050": 1000}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for wname, start in WINDOWS.items():
        path = OUT / f"cycle-{start}.csv"
        inf = path.with_suffix(".infosets.csv")
        if not inf.exists():
            subprocess.run([fr.BIN, "cycle", "--games", ",".join(GAMES), "--algos", ",".join(RULES.values()), "--steps", str(start),
                            "--window", "50", "--jobs", "3", "--out", str(path)], check=True, cwd=ROOT,
                           creationflags=fr.BELOW_NORMAL if os.name == "nt" else 0)
            path.unlink()  # the per-action record is not needed here
        d = pd.read_csv(inf, usecols=["game", "rule", "step", "infoset", "pace"])
        d = d.sort_values(["game", "rule", "infoset", "step"])
        key = {v: k for k, v in RULES.items()}
        for (g, r), x in d.groupby(["game", "rule"]):
            p = x.pivot(index="infoset", columns="step", values="pace")
            diff = p.diff(axis=1).iloc[:, 1:]
            first = p.iloc[:, 0]
            # the first pass of the 1-50 window starts from product 1
            rose = (diff > 1e-12 * p.abs().iloc[:, 1:]).any(axis=1) | ((first > 1 + 1e-12) if start == 0 else False)
            fell = (diff < -1e-12 * p.abs().iloc[:, 1:]).any(axis=1) | ((first < 1 - 1e-12) if start == 0 else False)
            rows.append({"window": wname, "game": g, "rule": key.get(r, r), "infosets": len(p), "grown": int((p > 1 + 1e-12).any(axis=1).sum()),
                         "lifted": int(rose.sum()), "shrunk": int(fell.sum())})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "f14-touch.csv", index=False)
    lines = ["# Topic 14 follow-up 4: infosets growth touches early", "", "Written by `experiments/f14_touch.py` (method in its docstring).", "",
             "| Game | Infosets | Window | UCF lifted / shrunk | GROW grown / lifted / shrunk | GROWOFF grown / lifted / shrunk |", "|---|---|---|---|---|---|"]
    for g in GAMES:
        for w in WINDOWS:
            x = t[(t.game == g) & (t.window == w)].set_index("rule")
            u, gr, go = x.loc["UCF"], x.loc["GROW"], x.loc["GROWOFF"]
            lines.append(f"| `{g}` | {u.infosets} | {w} | {u.lifted} / {u.shrunk} | {gr.grown} / {gr.lifted} / {gr.shrunk} | {go.grown} / {go.lifted} / {go.shrunk} |")
    (ROOT / "results" / "f14-touch.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    fr.rep_shift.lower_priority()
    main()
