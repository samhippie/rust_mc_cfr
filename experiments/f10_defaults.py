"""Topic 10 follow-ups: existing rules behave exactly as before this round's Rust change

    python experiments/f10_defaults.py

Runs the same `lab run` (--nc precise given on both sides, --jobs 4, --events and --support) with
the binary built from 8f277c3 (lab-8f277c3.exe, target-alt2's build of the clean tree) and with
this round's binary (lab-8f277c3+f10.exe: /pacegrowtest:W:Q:B[:pooled][:double] and `lab cycle
--kick`), and compares the result CSVs (every column but seconds), the events and the support
logs line for line. Also `lab cycle` (no kick) under UCF and GROW on one game. Topic 16's panel
(experiments/f16_defaults.py) plus the rules next to what this round touched: GROW, GROWOFF, PMU
(gainp pooled with mass), the pace with the gain pooled. Writes results/f10-defaults.txt.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/bin")
BINS = {"before": PIN / "lab-8f277c3.exe", "after": PIN / "lab-8f277c3+f10.exe"}
TMP = PIN / "defaults"
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
R = "pdcfr+" + T
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
RULES = ["pdcfr+", R, UNDO, f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}", UCF,
         f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5{T}",
         f"pdcfr+/gainp:10:0.6:mass/pace:0.1:undo{T}",
         "pcfr+/apc:5", "wpcfr+/apc:9", "wpcfr+", f"pdcfr+/apc:9{T}", "pcfr+/mi", "pcfr+/mi:local", "pcfr+/mi:10000", "pcfr+/mi:local:rel",
         "pcfr+/ir", "pcfr+/guess:cur:1:0.3333333333", "pcfr+/restart-avg:0.5", "pcfr+/restart-avg:0.3679", "pdcfr+/restart-avg:0.5",
         "pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10", "pcfr+/chop:0.1", "pcfr+/chop:0.001:abs", "pcfr+/restart:0.1:abs",
         f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5/pacegrowoff{T}",
         f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo{T}", f"pdcfr+/gainp:10:0.6:pooled/pace:0.1:undo/pacegrow:2:4:2{T}",
         f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesym/pacegrow:8:10:3{T}"]
GROW = RULES[5]
GAMES = ["duel:seed=51", "leduc:bets=2-2", "signal:seed=5", "liars-dice:sides=5:dice=1-1:wild=1", "kuhn", "leduc+scale:1.0000000001"]


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    lines = []
    files = {}
    for side, b in BINS.items():
        out, ev, sup = TMP / f"{side}.csv", TMP / f"{side}-events.csv", TMP / f"{side}-support.csv"
        for p in (out, ev, sup):
            if p.exists():
                p.unlink()
        subprocess.run([str(b), "run", "--jobs", "4", "--games", ",".join(GAMES), "--algos", ",".join(RULES), "--est", "full",
                        "--steps", "5000", "--points", "4", "--nc", "precise", "--out", str(out), "--events", str(ev), "--support", str(sup)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=0x4000)
        cyc = TMP / f"{side}-cycle.csv"
        subprocess.run([str(b), "cycle", "--games", "duel:seed=51,leduc:bets=2-2", "--algos", f"{UCF},{GROW}", "--steps", "3000", "--window", "20",
                        "--jobs", "1", "--out", str(cyc)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=0x4000)
        files[side] = (out, ev, sup, cyc, cyc.with_suffix(".infosets.csv"))
    ok = True
    a = pd.read_csv(files["before"][0]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
    b = pd.read_csv(files["after"][0]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
    same = a.equals(b)
    lines.append(f"before against after: lab run: {len(a)} rows ({a.run_id.nunique()} runs: {len(GAMES)} games x {len(RULES)} rules, "
                 f"5,000 iterations); identical apart from seconds: {same}")
    ok &= same
    for k, what in ((1, "events"), (2, "support"), (3, "cycle actions"), (4, "cycle infosets")):
        x = sorted(Path(files["before"][k]).read_text().splitlines())
        y = sorted(Path(files["after"][k]).read_text().splitlines())
        lines.append(f"  {what}: {len(x)} lines; identical: {x == y}")
        ok &= x == y
    text = "\n".join(["Topic 10 follow-ups: defaults unchanged (experiments/f10_defaults.py)",
                      f"before: {BINS['before']}", f"after: {BINS['after']}", "both with --nc precise", f"rules: {RULES}", f"games: {GAMES}", ""]
                     + lines) + "\n"
    (RESULTS / "f10-defaults.txt").write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
